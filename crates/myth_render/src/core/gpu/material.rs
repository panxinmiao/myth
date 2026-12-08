//! Material operations
//!
//! Uses an "Ensure -> Check -> Rebuild" pattern:
//! 1. Ensure all GPU resources exist with up-to-date data
//! 2. Compare physical resource IDs for changes (decide `BindGroup` rebuild)
//! 3. Update material version number (for Pipeline cache)
//!
//! # Three-dimensional version tracking separation
//!
//! 1. **Resource topology (`BindGroup`)**: Tracked by `ResourceIdSet`
//!    - Texture/sampler/Buffer ID changes -> rebuild `BindGroup`
//!
//! 2. **Resource content (Buffer Data)**: Tracked by `BufferRef`
//!    - Atomic version number changes -> upload Buffer
//!
//! 3. **Pipeline state (`RenderPipeline`)**: Tracked by `Material.version()`
//!    - Depth write/transparency/double-sided rendering changes -> switch Pipeline

use std::{mem::size_of, num::NonZeroU32, ops::Range, sync::Arc};

use crate::core::gpu::{AssetTexturePhysicalBinding, AssetTextureStateSnapshot};
use myth_assets::MaterialHandle;
use myth_resources::buffer::CpuBufferStamp;
use myth_resources::material::{
    CanonicalMaterialBindingStamp, Material, MaterialPipelineOverrides, MaterialSettings,
    RenderableMaterialTrait, ShaderTemplateMode, SharedStorageMaterialBindingSnapshot,
};
use myth_resources::shader_defines::ShaderDefines;
use smallvec::SmallVec;

use myth_resources::texture::TextureSource;
use myth_resources::{
    Binding, BindingDesc, BindingResource, BufferRef, ResourceBuilder, SharedBufferSnapshot,
    WgslStructName,
};

use super::uniform_pages::{MaterialUniformRegion, UniformUpload};
use super::{ResourceIdSet, ResourceManager, hash_layout_entries};

/// Ordered texture state captured for one graph-attempt material plan.
///
/// Asset entries retain both ready and unavailable CPU stamps. Attachments
/// carry no Asset snapshot but keep their exact logical source identity.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlannedMaterialTexture {
    pub(crate) source: TextureSource,
    pub(crate) asset: Option<AssetTextureStateSnapshot>,
    pub(crate) physical: Option<AssetTexturePhysicalBinding>,
}

/// Immutable shader/raster state for one exact Material generation.
///
/// The snapshot is derived only after DPE selects a live material. Once its
/// exact `GpuMaterial` is published, the persistent cache owns this value so
/// warm frames reuse it without rebuilding `ShaderDefines` during graph
/// construction.
pub(crate) struct MaterialPipelineSnapshot {
    settings: MaterialSettings,
    overrides: MaterialPipelineOverrides,
    use_transmission: bool,
    shader_name: &'static str,
    shader_template: Option<&'static str>,
    shader_template_mode: ShaderTemplateMode,
    shader_template_identity: Option<u64>,
    depth_shader_template: Option<&'static str>,
    depth_shader_template_identity: Option<u64>,
    shader_defines: ShaderDefines,
}

impl MaterialPipelineSnapshot {
    #[must_use]
    pub(crate) fn capture(material: &Material) -> Self {
        let depth_shader_template = material.depth_shader_template();
        let shader_template = material.shader_template();
        let shader_template_mode = material.shader_template_mode();
        Self {
            settings: material.settings(),
            overrides: material.pipeline_overrides(),
            use_transmission: material.use_transmission(),
            shader_name: material.shader_name(),
            shader_template,
            shader_template_mode,
            shader_template_identity: shader_template.map(|source| {
                crate::pipeline::shader_manager::hash_inline_template_identity(
                    source,
                    shader_template_mode,
                )
            }),
            depth_shader_template,
            depth_shader_template_identity: depth_shader_template.map(|source| {
                crate::pipeline::shader_manager::hash_inline_template_identity(
                    source,
                    ShaderTemplateMode::Template,
                )
            }),
            shader_defines: material.shader_defines(),
        }
    }

    #[inline]
    pub(crate) const fn settings(&self) -> MaterialSettings {
        self.settings
    }

    pub(crate) const fn overrides(&self) -> MaterialPipelineOverrides {
        self.overrides
    }

    pub(crate) fn writes_scene_depth(&self) -> bool {
        self.overrides.writes_scene_depth(&self.settings)
    }

    #[inline]
    pub(crate) const fn use_transmission(&self) -> bool {
        self.use_transmission
    }

    #[inline]
    pub(crate) const fn shader_name(&self) -> &'static str {
        self.shader_name
    }

    #[inline]
    pub(crate) const fn shader_template(&self) -> Option<&'static str> {
        self.shader_template
    }

    #[inline]
    pub(crate) const fn shader_template_mode(&self) -> ShaderTemplateMode {
        self.shader_template_mode
    }

    /// Inline shader bytes belong to this immutable material generation.
    /// Named sources still consult the manager so registered overrides remain
    /// visible without requiring a material mutation.
    pub(crate) fn shader_identity(&self, manager: &crate::pipeline::ShaderManager) -> u64 {
        self.shader_template_identity.unwrap_or_else(|| {
            manager.source_identity_hash(crate::pipeline::ShaderSource::File(self.shader_name))
        })
    }

    /// A material-specific depth source is part of the immutable pipeline
    /// generation and its source identity participates in every utility cache.
    pub(crate) fn depth_shader_source(&self) -> crate::pipeline::ShaderSource<'_> {
        match self.depth_shader_template {
            Some(source) => crate::pipeline::ShaderSource::Inline {
                name: self.shader_name,
                source,
                mode: ShaderTemplateMode::Template,
            },
            None => crate::pipeline::ShaderSource::File("entry/utility/depth_prepass"),
        }
    }

    /// Inline sources are immutable for this generation, so hash their bytes
    /// once rather than once per caster per frame. Named built-ins still go
    /// through the manager to observe explicitly registered template overrides.
    pub(crate) fn depth_shader_identity(&self, manager: &crate::pipeline::ShaderManager) -> u64 {
        self.depth_shader_template_identity
            .unwrap_or_else(|| manager.source_identity_hash(self.depth_shader_source()))
    }

    #[inline]
    pub(crate) const fn shader_defines(&self) -> &ShaderDefines {
        &self.shader_defines
    }
}

/// Typed reason why one live Material could not publish an immutable CPU
/// preparation recipe for this graph attempt.
///
/// `PublicationBusy` is deliberately distinct from epoch/topology drift: a
/// future worker scheduler may retry the former at a scheduling boundary,
/// while the current serial coordinator fails both cases closed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PlannedMaterialRecipeCaptureError {
    PublicationBusy,
    EpochDrift,
    TopologyDrift,
}

enum PlannedMaterialBindingResource {
    PrimaryUniform {
        size: Option<u64>,
    },
    Buffer {
        buffer: BufferRef,
        offset: u64,
        size: Option<u64>,
        data: Option<Range<usize>>,
    },
    SharedBuffer(SharedBufferSnapshot),
    StorageSlot(usize),
    Texture(Option<TextureSource>),
}

#[cfg(test)]
thread_local! {
    static BUILDER_MATERIALIZATIONS: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

// Both residency checks and bind group creation resolve the same frozen declaration.
enum FrozenBindingResource<'a> {
    Buffer {
        buffer: &'a BufferRef,
        offset: u64,
        size: Option<u64>,
        data: Option<&'a [u8]>,
    },
    SharedBuffer(&'a SharedBufferSnapshot),
    Texture(&'a Option<TextureSource>),
}

struct PlannedMaterialBinding {
    resource: PlannedMaterialBindingResource,
    visibility: wgpu::ShaderStages,
    name: Range<usize>,
    struct_name: Option<PlannedMaterialStructName>,
    desc: BindingDesc,
}

enum PlannedMaterialStructName {
    Generator(fn(&str) -> String),
    Name(Range<usize>),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct SharedStorageMaterialStamp {
    pub(crate) primary: CanonicalMaterialBindingStamp,
    storage: SmallVec<[CpuBufferStamp; 2]>,
}
impl SharedStorageMaterialStamp {
    fn storage_stamps(
        storage: &[SharedBufferSnapshot],
    ) -> impl Iterator<Item = CpuBufferStamp> + '_ {
        storage.iter().map(|resource| {
            let buffer = resource.buffer();
            CpuBufferStamp {
                id: buffer.id,
                usage: buffer.usage,
                size: buffer.size,
                version: buffer.version,
            }
        })
    }

    fn capture(primary: CanonicalMaterialBindingStamp, storage: &[SharedBufferSnapshot]) -> Self {
        Self {
            primary,
            storage: Self::storage_stamps(storage).collect(),
        }
    }

    pub(crate) fn matches(&self, snapshot: &SharedStorageMaterialBindingSnapshot) -> bool {
        self.primary == snapshot.primary
            && self
                .storage
                .iter()
                .copied()
                .eq(Self::storage_stamps(&snapshot.storage))
    }
}

/// Allocation-free resident proof, captured without holding a Material gate.
pub(crate) struct SharedStorageMaterialCache {
    stamp: SharedStorageMaterialStamp,
    capacities: SmallVec<[u64; 2]>,
    uploaded_versions: SmallVec<[u64; 2]>,
}
impl SharedStorageMaterialCache {
    fn accepts(&self, snapshot: &SharedStorageMaterialBindingSnapshot) -> bool {
        self.stamp.primary == snapshot.primary
            && self.stamp.storage.len() == snapshot.storage.len()
            && self
                .stamp
                .storage
                .iter()
                .zip(&snapshot.storage)
                .enumerate()
                .all(|(i, (old, new))| {
                    let new = new.buffer();
                    old.id == new.id
                        && old.usage == new.usage
                        && old.size == new.size
                        && self.capacities[i] >= new.size as u64
                        && self.uploaded_versions[i] <= new.version
                })
    }
}

/// Private to one owned capture -> candidate call. ResourceManager stays
/// exclusively borrowed until this proof is consumed by candidate preparation.
struct OwnedSharedMaterialProof {
    handle: MaterialHandle,
    asset_version: u32,
    asset_identity: u64,
    material_version: u64,
    bind_group_id: u64,
    cache: SharedStorageMaterialCache,
}

impl OwnedSharedMaterialProof {
    fn matches(&self, handle: MaterialHandle, material: &GpuMaterial) -> bool {
        self.handle == handle
            && self.asset_version == material.asset_version
            && self.asset_identity == material.asset_identity
            && self.material_version == material.version
            && self.bind_group_id == material.bind_group_id
    }
}

/// Attempt-owned immutable CPU recipe copied from one coherent Material read
/// window.
///
/// The publication guard never escapes [`Self::capture`]. Buffer bytes and
/// binding metadata are copied into retained flat arenas; shared storage keeps
/// its immutable owned snapshot without copying the payload. Subsequent
/// upload/layout/BindGroup/WGPU work cannot observe owner-local mutation and
/// never needs to hold either the Material gate or AssetStorage gate.
pub(crate) struct PlannedMaterialRecipe {
    #[cfg(feature = "rdg_bench_support")]
    builder_capture_calls: u64,
    pipeline_snapshot: Option<Arc<MaterialPipelineSnapshot>>,
    canonical_binding_stamp: Option<CanonicalMaterialBindingStamp>,
    canonical_fast_path: bool,
    shared_storage: Option<SharedStorageMaterialBindingSnapshot>,
    shared_fast_path: bool,
    share_binding_snapshot: bool,
    uniform_buffer: Option<BufferRef>,
    uniform_bytes: Vec<u8>,
    layout: Arc<MaterialBindingLayout>,
}

/// A captured binding declaration can outlive any one revision of its primary uniform.
struct MaterialBindingLayout {
    topology_sources: Vec<TextureSource>,
    bindings: Vec<PlannedMaterialBinding>,
    binding_strings: String,
    binding_bytes: Vec<u8>,
}

const MATERIAL_RECIPE_BINDING_BASELINE: usize = 24;
const MATERIAL_RECIPE_BYTE_BASELINE: usize = 256;

impl MaterialBindingLayout {
    fn new() -> Self {
        Self {
            topology_sources: Vec::with_capacity(MATERIAL_RECIPE_BINDING_BASELINE),
            bindings: Vec::with_capacity(MATERIAL_RECIPE_BINDING_BASELINE),
            binding_strings: String::with_capacity(MATERIAL_RECIPE_BYTE_BASELINE),
            binding_bytes: Vec::with_capacity(MATERIAL_RECIPE_BYTE_BASELINE),
        }
    }
}

impl PlannedMaterialRecipe {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            #[cfg(feature = "rdg_bench_support")]
            builder_capture_calls: 0,
            pipeline_snapshot: None,
            canonical_binding_stamp: None,
            canonical_fast_path: false,
            shared_storage: None,
            shared_fast_path: false,
            share_binding_snapshot: false,
            uniform_buffer: None,
            uniform_bytes: Vec::with_capacity(MATERIAL_RECIPE_BYTE_BASELINE),
            layout: Arc::new(MaterialBindingLayout::new()),
        }
    }

    /// Capture every mutable Material input needed by live preparation under
    /// one non-blocking publication read. Exact canonical warm generations
    /// retain the zero-ResourceBuilder path; generic/cold generations copy the
    /// complete builder recipe and inline bytes before releasing the guard.
    pub(crate) fn capture(
        &mut self,
        material: &Material,
        expected_version: u64,
        expected_topology: &[TextureSource],
        cached_pipeline: Option<Arc<MaterialPipelineSnapshot>>,
        cached_canonical_stamp: Option<CanonicalMaterialBindingStamp>,
        shared_cache: Option<&SharedStorageMaterialCache>,
    ) -> Result<(), PlannedMaterialRecipeCaptureError> {
        self.clear();
        #[cfg(feature = "rdg_bench_support")]
        {
            self.builder_capture_calls = 0;
        }

        let Some(publication) = material.try_read_publication() else {
            return Err(PlannedMaterialRecipeCaptureError::PublicationBusy);
        };
        let version = material.data.version();
        if version != expected_version {
            return Err(PlannedMaterialRecipeCaptureError::EpochDrift);
        }

        let layout = Arc::get_mut(&mut self.layout).expect("cleared material layout");
        material.data.visit_textures(&mut |source| {
            layout.topology_sources.push(*source);
        });
        if layout.topology_sources != expected_topology {
            drop(publication);
            self.clear();
            return Err(PlannedMaterialRecipeCaptureError::TopologyDrift);
        }

        let canonical_binding_stamp = material
            .data
            .canonical_binding_stamp()
            .filter(|stamp| stamp.topology_epoch == expected_version);
        self.canonical_binding_stamp = canonical_binding_stamp;
        self.shared_storage = material
            .data
            .shared_storage_binding_snapshot()
            .filter(|snapshot| snapshot.primary.topology_epoch == expected_version);
        self.share_binding_snapshot = material.data.share_material_binding_snapshot();
        let has_exact_cached_pipeline = cached_pipeline.is_some();
        self.pipeline_snapshot = Some(
            cached_pipeline
                .unwrap_or_else(|| Arc::new(MaterialPipelineSnapshot::capture(material))),
        );

        // Only an exact resident canonical stamp may omit the generic recipe.
        // If the uniform content stamp changed, capture its bytes below so the
        // post-guard phase can upload it without reopening the Material.
        self.canonical_fast_path = has_exact_cached_pipeline
            && self.shared_storage.is_none()
            && canonical_binding_stamp.is_some()
            && canonical_binding_stamp == cached_canonical_stamp;
        self.shared_fast_path = has_exact_cached_pipeline
            && self
                .shared_storage
                .as_ref()
                .zip(shared_cache)
                .is_some_and(|(snapshot, cache)| cache.accepts(snapshot));
        if !self.canonical_fast_path && !self.shared_fast_path {
            #[cfg(feature = "rdg_bench_support")]
            {
                self.builder_capture_calls += 1;
            }
            let mut builder = ResourceBuilder::new();
            material.define_bindings(&mut builder);
            if !builder_texture_topology_matches(&builder, expected_topology) {
                drop(publication);
                self.clear();
                return Err(PlannedMaterialRecipeCaptureError::TopologyDrift);
            }

            self.uniform_buffer = Some(material.data.uniform_buffer());
            material.data.with_uniform_bytes(&mut |bytes| {
                self.uniform_bytes.extend_from_slice(bytes);
            });
            for binding in builder.bindings {
                let Binding {
                    resource,
                    visibility,
                    name,
                    struct_name,
                    desc,
                } = binding;
                let name = append_recipe_string(&mut layout.binding_strings, name);
                let struct_name = struct_name.map(|name| match name {
                    WgslStructName::Generator(generator) => {
                        PlannedMaterialStructName::Generator(generator)
                    }
                    WgslStructName::Name(name) => PlannedMaterialStructName::Name(
                        append_recipe_string(&mut layout.binding_strings, &name),
                    ),
                });
                let resource = match resource {
                    BindingResource::Buffer {
                        buffer,
                        offset: 0,
                        size,
                        data: None,
                    } if layout.bindings.is_empty()
                        && self.uniform_buffer.as_ref() == Some(&buffer) =>
                    {
                        PlannedMaterialBindingResource::PrimaryUniform { size }
                    }
                    BindingResource::Buffer {
                        buffer,
                        offset,
                        size,
                        data,
                    } => {
                        let data = data.map(|bytes| {
                            let start = layout.binding_bytes.len();
                            layout.binding_bytes.extend_from_slice(bytes);
                            start..layout.binding_bytes.len()
                        });
                        PlannedMaterialBindingResource::Buffer {
                            buffer,
                            offset,
                            size,
                            data,
                        }
                    }
                    BindingResource::Texture(source) => {
                        PlannedMaterialBindingResource::Texture(source)
                    }
                    BindingResource::SharedBuffer(snapshot) => {
                        PlannedMaterialBindingResource::SharedBuffer(snapshot)
                    }
                    BindingResource::_Phantom(_) => unreachable!(),
                };
                layout.bindings.push(PlannedMaterialBinding {
                    resource,
                    visibility,
                    name,
                    struct_name,
                    desc,
                });
            }
            if let Some(storage) = &self.shared_storage {
                if self.matches_shared_shape(storage) {
                    // A certified tail uses one ordered array of generations.
                    // Detached frames can supply that array independently.
                    for (slot, binding) in Arc::get_mut(&mut self.layout)
                        .expect("capturing material layout")
                        .bindings
                        .iter_mut()
                        .filter(|binding| {
                            matches!(
                                binding.resource,
                                PlannedMaterialBindingResource::SharedBuffer(_)
                            )
                        })
                        .enumerate()
                    {
                        binding.resource = PlannedMaterialBindingResource::StorageSlot(slot);
                    }
                } else {
                    self.shared_storage = None;
                }
            }
        }

        if material.data.version() != expected_version {
            drop(publication);
            self.clear();
            return Err(PlannedMaterialRecipeCaptureError::EpochDrift);
        }
        drop(publication);
        Ok(())
    }

    #[inline]
    pub(crate) fn topology_sources(&self) -> &[TextureSource] {
        &self.layout.topology_sources
    }

    pub(crate) fn pipeline_snapshot(&self) -> &Arc<MaterialPipelineSnapshot> {
        self.pipeline_snapshot
            .as_ref()
            .expect("captured Material recipe lost its pipeline snapshot")
    }

    #[cfg(feature = "rdg_bench_support")]
    pub(crate) const fn benchmark_builder_capture_calls(&self) -> u64 {
        self.builder_capture_calls
    }

    #[cfg(feature = "rdg_bench_support")]
    pub(crate) const fn benchmark_recipe_kind(&self) -> u8 {
        if self.canonical_fast_path {
            0
        } else if self.shared_fast_path {
            1
        } else {
            2
        }
    }

    pub(crate) fn take_pipeline_snapshot(&mut self) -> Arc<MaterialPipelineSnapshot> {
        self.pipeline_snapshot
            .take()
            .expect("captured Material recipe lost its pipeline snapshot")
    }

    fn bindings<'a>(
        &'a self,
        storage: &'a [SharedBufferSnapshot],
    ) -> impl ExactSizeIterator<Item = (&'a PlannedMaterialBinding, FrozenBindingResource<'a>)>
    {
        self.layout.bindings.iter().map(move |binding| {
            let resource = match &binding.resource {
                PlannedMaterialBindingResource::PrimaryUniform { size } => {
                    FrozenBindingResource::Buffer {
                        buffer: self
                            .uniform_buffer
                            .as_ref()
                            .expect("captured primary uniform"),
                        offset: 0,
                        size: *size,
                        data: None,
                    }
                }
                PlannedMaterialBindingResource::Buffer {
                    buffer,
                    offset,
                    size,
                    data,
                } => FrozenBindingResource::Buffer {
                    buffer,
                    offset: *offset,
                    size: *size,
                    data: data
                        .as_ref()
                        .map(|range| &self.layout.binding_bytes[range.clone()]),
                },
                PlannedMaterialBindingResource::Texture(source) => {
                    FrozenBindingResource::Texture(source)
                }
                PlannedMaterialBindingResource::SharedBuffer(snapshot) => {
                    FrozenBindingResource::SharedBuffer(snapshot)
                }
                PlannedMaterialBindingResource::StorageSlot(slot) => {
                    FrozenBindingResource::SharedBuffer(&storage[*slot])
                }
            };
            (binding, resource)
        })
    }

    fn materialize_builder<'a>(
        &'a self,
        storage: &'a [SharedBufferSnapshot],
    ) -> ResourceBuilder<'a> {
        #[cfg(test)]
        BUILDER_MATERIALIZATIONS.with(|n| n.set(n.get() + 1));
        let mut builder = ResourceBuilder::new();
        for (binding, resource) in self.bindings(storage) {
            let resource = match resource {
                FrozenBindingResource::Buffer {
                    buffer,
                    offset,
                    size,
                    data,
                } => BindingResource::Buffer {
                    buffer: buffer.clone(),
                    offset,
                    size,
                    data,
                },
                FrozenBindingResource::Texture(source) => BindingResource::Texture(*source),
                FrozenBindingResource::SharedBuffer(snapshot) => {
                    BindingResource::SharedBuffer(snapshot.clone())
                }
            };
            let name = &self.layout.binding_strings[binding.name.clone()];
            let struct_name = binding.struct_name.as_ref().map(|name| match name {
                PlannedMaterialStructName::Generator(generator) => {
                    WgslStructName::Generator(*generator)
                }
                PlannedMaterialStructName::Name(range) => {
                    WgslStructName::Name(self.layout.binding_strings[range.clone()].to_owned())
                }
            });
            builder.bindings.push(Binding {
                resource,
                visibility: binding.visibility,
                name,
                struct_name,
                desc: copy_binding_desc(&binding.desc),
            });
        }
        builder
    }

    fn paged_uniform_stamp(&self, storage: &[SharedBufferSnapshot]) -> Option<CpuBufferStamp> {
        let stamp = self
            .canonical_binding_stamp
            .or_else(|| {
                self.shared_storage
                    .as_ref()
                    .map(|snapshot| snapshot.primary)
            })?
            .uniform;
        let (primary, resource) = self.bindings(storage).next()?;
        let FrozenBindingResource::Buffer {
            buffer,
            offset,
            size,
            data: None,
        } = resource
        else {
            return None;
        };
        (buffer.id == stamp.id
            && buffer.size == stamp.size
            && buffer.version == stamp.version
            && buffer.usage == stamp.usage
            && offset == 0
            && size.is_none_or(|size| size == stamp.size as u64)
            && matches!(
                &primary.desc,
                BindingDesc::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    ..
                }
            ))
        .then_some(stamp)
    }

    pub(crate) fn captured_storage(&self) -> &[SharedBufferSnapshot] {
        self.shared_storage
            .as_ref()
            .map_or(&[], |s| s.storage.as_slice())
    }

    pub(crate) fn detach_storage(&mut self) {
        self.shared_storage
            .as_mut()
            .expect("certified material storage")
            .storage
            .clear();
    }

    pub(crate) fn shared_buffers(&self) -> impl Iterator<Item = &SharedBufferSnapshot> {
        self.buffers_with_storage(self.captured_storage())
    }

    fn buffers_with_storage<'a>(
        &'a self,
        storage: &'a [SharedBufferSnapshot],
    ) -> impl Iterator<Item = &'a SharedBufferSnapshot> {
        self.layout
            .bindings
            .iter()
            .filter_map(|binding| match &binding.resource {
                PlannedMaterialBindingResource::SharedBuffer(snapshot) => Some(snapshot),
                _ => None,
            })
            .chain(storage)
    }

    pub(crate) fn matches_extracted_storage(
        &self,
        current: Option<&SharedStorageMaterialBindingSnapshot>,
    ) -> bool {
        match (self.shared_storage.as_ref(), current) {
            (None, None) => true,
            (Some(captured), Some(current)) => {
                captured.primary == current.primary
                    && captured.storage.len() == current.storage.len()
                    && captured
                        .storage
                        .iter()
                        .zip(&current.storage)
                        .all(|(a, b)| a.same_snapshot(b))
            }
            _ => false,
        }
    }

    /// Replace only the frozen generations of a previously certified storage
    /// tail. The caller holds the same material publication revision and
    /// exclusive recipe ownership; old detached views retain their snapshots.
    pub(crate) fn refresh_extracted_storage(
        &mut self,
        current: &SharedStorageMaterialBindingSnapshot,
    ) -> bool {
        let Some(previous) = &self.shared_storage else {
            return false;
        };
        if self.shared_fast_path
            || previous.primary != current.primary
            || previous.storage.len() != current.storage.len()
            || previous
                .storage
                .iter()
                .zip(&current.storage)
                .any(|(old, new)| {
                    let old = old.buffer();
                    let new = new.buffer();
                    old.id != new.id || old.usage != new.usage || old.size != new.size
                })
        {
            return false;
        }

        self.shared_storage = Some(current.clone());
        true
    }

    pub(crate) fn primary_uniform(&self) -> Option<&BufferRef> {
        self.uniform_buffer.as_ref()
    }

    /// Capture a content revision while the caller holds the material publication read.
    /// Only materials which declare an exact binding shape can share its layout.
    pub(crate) fn with_updated_uniform(
        &self,
        material: &Material,
        topology: &[TextureSource],
        storage: Option<&SharedStorageMaterialBindingSnapshot>,
    ) -> Option<Self> {
        let canonical = material.data.canonical_binding_stamp();
        let (old, new) = match (&self.shared_storage, storage) {
            (Some(old), Some(new)) => (old.primary, new.primary),
            (None, None) => (self.canonical_binding_stamp?, canonical?),
            _ => return None,
        };
        if old.topology_epoch != new.topology_epoch
            || new.topology_epoch != material.data.version()
            || self.topology_sources() != topology
            || old.uniform.id != new.uniform.id
            || old.uniform.size != new.uniform.size
            || old.uniform.usage != new.uniform.usage
        {
            return None;
        }
        let primary = material.data.uniform_buffer();
        if self.extracted_primary_uniform().is_err()
            || primary.id != new.uniform.id
            || primary.version != new.uniform.version
            || primary.size != new.uniform.size
            || primary.usage != new.uniform.usage
        {
            return None;
        }
        let mut bytes = Vec::new();
        material
            .data
            .with_uniform_bytes(&mut |v| bytes.extend_from_slice(v));
        if bytes.len() != primary.size {
            return None;
        }
        Some(Self {
            #[cfg(feature = "rdg_bench_support")]
            builder_capture_calls: 0,
            pipeline_snapshot: self.pipeline_snapshot.clone(),
            canonical_binding_stamp: canonical
                .filter(|stamp| stamp.topology_epoch == new.topology_epoch),
            canonical_fast_path: false,
            shared_storage: storage.cloned(),
            shared_fast_path: false,
            share_binding_snapshot: material.data.share_material_binding_snapshot(),
            uniform_buffer: Some(primary),
            uniform_bytes: bytes,
            layout: Arc::clone(&self.layout),
        })
    }

    /// Checks the captured recipe before relying on material publications alone.
    pub(crate) fn has_canonical_uniform_and_textures(&self) -> bool {
        self.shared_storage.is_none()
            && self.paged_uniform_stamp(&[]).is_some()
            && self.layout.bindings.iter().skip(1).all(|binding| {
                matches!(
                    &binding.resource,
                    PlannedMaterialBindingResource::Texture(_)
                )
            })
    }

    pub(crate) fn extracted_primary_uniform(&self) -> Result<&BufferRef, &'static str> {
        let Some(primary) = self.uniform_buffer.as_ref() else {
            return Err("extracted material has no primary uniform");
        };
        for (index, binding) in self.layout.bindings.iter().enumerate() {
            match (&binding.resource, &binding.desc) {
                (
                    PlannedMaterialBindingResource::PrimaryUniform { size },
                    BindingDesc::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        ..
                    },
                ) if index == 0
                    && primary.size != 0
                    && primary
                        .usage
                        .contains(wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST)
                    && size.is_none_or(|size| size == primary.size as u64)
                    && self.uniform_bytes.len() == primary.size => {}
                (PlannedMaterialBindingResource::Texture(_), BindingDesc::Texture { .. })
                | (
                    PlannedMaterialBindingResource::StorageSlot(_),
                    BindingDesc::Buffer {
                        ty: wgpu::BufferBindingType::Storage { read_only: true },
                        has_dynamic_offset: false,
                        ..
                    },
                ) if index > 0 => {}
                _ => return Err("extracted material has an unsupported binding"),
            }
        }
        if self.layout.bindings.is_empty() {
            return Err("extracted material has no primary uniform binding");
        }
        Ok(primary)
    }

    fn matches_shared_shape(&self, snapshot: &SharedStorageMaterialBindingSnapshot) -> bool {
        let Some(primary) = self.uniform_buffer.as_ref() else {
            return false;
        };
        let stamp = snapshot.primary.uniform;
        if primary.id != stamp.id
            || primary.version != stamp.version
            || primary.usage != stamp.usage
            || primary.size != stamp.size
        {
            return false;
        }
        let mut shared = snapshot.storage.iter();
        let mut tail = false;
        for (index, binding) in self.layout.bindings.iter().enumerate() {
            match &binding.resource {
                PlannedMaterialBindingResource::PrimaryUniform { .. }
                    if index == 0
                        && matches!(
                            &binding.desc,
                            BindingDesc::Buffer {
                                ty: wgpu::BufferBindingType::Uniform,
                                has_dynamic_offset: false,
                                ..
                            }
                        ) => {}
                PlannedMaterialBindingResource::Texture(_) if index > 0 && !tail => {}
                PlannedMaterialBindingResource::SharedBuffer(actual) => {
                    tail = true;
                    if !matches!(
                        &binding.desc,
                        BindingDesc::Buffer {
                            ty: wgpu::BufferBindingType::Storage { .. },
                            has_dynamic_offset: false,
                            ..
                        }
                    ) {
                        return false;
                    }
                    if !shared
                        .next()
                        .is_some_and(|expected| expected.same_snapshot(actual))
                    {
                        return false;
                    }
                }
                _ => return false,
            }
        }
        !self.layout.bindings.is_empty() && shared.next().is_none()
    }

    pub(crate) fn clear(&mut self) {
        self.pipeline_snapshot = None;
        self.canonical_binding_stamp = None;
        self.canonical_fast_path = false;
        self.shared_storage = None;
        self.shared_fast_path = false;
        self.uniform_buffer = None;
        self.uniform_bytes.clear();
        if let Some(layout) = Arc::get_mut(&mut self.layout) {
            layout.topology_sources.clear();
            layout.bindings.clear();
            layout.binding_strings.clear();
            layout.binding_bytes.clear();
        } else {
            self.layout = Arc::new(MaterialBindingLayout::new());
        }
    }

    pub(crate) fn active_bytes(&self) -> usize {
        self.uniform_bytes.len()
            + self
                .layout
                .topology_sources
                .len()
                .saturating_mul(size_of::<TextureSource>())
            + self
                .layout
                .bindings
                .len()
                .saturating_mul(size_of::<PlannedMaterialBinding>())
            + self.layout.binding_strings.len()
            + self.layout.binding_bytes.len()
    }

    pub(crate) fn retained_bytes(&self) -> usize {
        self.uniform_bytes.capacity()
            + self
                .layout
                .topology_sources
                .capacity()
                .saturating_mul(size_of::<TextureSource>())
            + self
                .layout
                .bindings
                .capacity()
                .saturating_mul(size_of::<PlannedMaterialBinding>())
            + self.layout.binding_strings.capacity()
            + self.layout.binding_bytes.capacity()
    }

    pub(crate) const fn baseline_bytes() -> usize {
        MATERIAL_RECIPE_BYTE_BASELINE * 3
            + MATERIAL_RECIPE_BINDING_BASELINE * size_of::<TextureSource>()
            + MATERIAL_RECIPE_BINDING_BASELINE * size_of::<PlannedMaterialBinding>()
    }

    /// Hysteretic family trimming is decided by `MaterialPlanStore`; once it
    /// fires, return this serial scratch recipe to its small warm baseline.
    pub(crate) fn trim_capacity(&mut self) {
        debug_assert_eq!(self.active_bytes(), 0);
        self.uniform_bytes.shrink_to(MATERIAL_RECIPE_BYTE_BASELINE);
        let layout = Arc::get_mut(&mut self.layout).expect("cleared material layout");
        layout
            .topology_sources
            .shrink_to(MATERIAL_RECIPE_BINDING_BASELINE);
        layout.bindings.shrink_to(MATERIAL_RECIPE_BINDING_BASELINE);
        layout
            .binding_strings
            .shrink_to(MATERIAL_RECIPE_BYTE_BASELINE);
        layout
            .binding_bytes
            .shrink_to(MATERIAL_RECIPE_BYTE_BASELINE);
    }
}

fn append_recipe_string(storage: &mut String, value: &str) -> Range<usize> {
    let start = storage.len();
    storage.push_str(value);
    start..storage.len()
}

fn copy_binding_desc(desc: &BindingDesc) -> BindingDesc {
    match desc {
        BindingDesc::Buffer {
            ty,
            has_dynamic_offset,
            min_binding_size,
        } => BindingDesc::Buffer {
            ty: *ty,
            has_dynamic_offset: *has_dynamic_offset,
            min_binding_size: *min_binding_size,
        },
        BindingDesc::Texture {
            sample_type,
            view_dimension,
            sampler_binding_type,
        } => BindingDesc::Texture {
            sample_type: *sample_type,
            view_dimension: *view_dimension,
            sampler_binding_type: *sampler_binding_type,
        },
    }
}

fn builder_texture_topology_matches(
    builder: &ResourceBuilder<'_>,
    expected: &[TextureSource],
) -> bool {
    let mut index = 0usize;
    for binding in &builder.bindings {
        let BindingResource::Texture(Some(source)) = &binding.resource else {
            continue;
        };
        if expected.get(index) != Some(source) {
            return false;
        }
        index += 1;
    }
    index == expected.len()
}

const PLANNED_MATERIAL_CANDIDATE_BASELINE: usize = 128;

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct PlannedMaterialCandidateId(NonZeroU32);

impl PlannedMaterialCandidateId {
    #[inline]
    fn from_index(index: usize) -> Self {
        let raw = u32::try_from(index)
            .ok()
            .and_then(|index| index.checked_add(1))
            .and_then(NonZeroU32::new)
            .expect("planned material candidate index exceeds u32::MAX - 1");
        Self(raw)
    }

    #[inline]
    pub(crate) const fn index(self) -> usize {
        self.0.get() as usize - 1
    }
}

#[derive(Clone, Copy)]
enum PlannedMaterialCandidateSource {
    Unavailable,
    Existing {
        expected_bind_group_id: u64,
    },
    Rebuild {
        observed_bind_group_id: Option<u64>,
        private_slot: usize,
    },
}

struct PlannedMaterialCandidate {
    handle: MaterialHandle,
    asset_version: u32,
    asset_identity: u64,
    material_version: u64,
    has_pending_textures: bool,
    canonical_binding_stamp: Option<CanonicalMaterialBindingStamp>,
    shared_storage_stamp: Option<SharedStorageMaterialStamp>,
    source: PlannedMaterialCandidateSource,
    result: Option<bool>,
    #[cfg(test)]
    canonical_fast_path: bool,
}

/// Graph-attempt owner for unpublished persistent Material candidates.
///
/// Candidate records stay compact; destructor-bearing `GpuMaterial` values
/// live in one retained side table and enter the persistent cache only after
/// the graph coordinator's final batched postflight succeeds.
pub(crate) struct PlannedMaterialCandidateBatch {
    candidates: Vec<PlannedMaterialCandidate>,
    private_materials: Vec<Option<Box<GpuMaterial>>>,
    published_count: usize,
}

impl PlannedMaterialCandidateBatch {
    #[cfg(feature = "rdg_bench_support")]
    pub(crate) fn benchmark_candidate_kind(&self, id: PlannedMaterialCandidateId) -> u8 {
        match self.candidates[id.index()].source {
            PlannedMaterialCandidateSource::Existing { .. } => 0,
            PlannedMaterialCandidateSource::Rebuild { .. } => 1,
            PlannedMaterialCandidateSource::Unavailable => 2,
        }
    }
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            candidates: Vec::with_capacity(PLANNED_MATERIAL_CANDIDATE_BASELINE),
            private_materials: Vec::with_capacity(PLANNED_MATERIAL_CANDIDATE_BASELINE),
            published_count: 0,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.candidates.is_empty() && self.private_materials.is_empty() && self.published_count == 0
    }

    #[cfg(test)]
    pub(crate) fn result(&self, id: PlannedMaterialCandidateId) -> bool {
        self.candidates
            .get(id.index())
            .and_then(|candidate| candidate.result)
            .expect("planned material candidate is unpublished or invalid")
    }

    #[inline]
    #[must_use]
    pub(crate) fn all_published(&self) -> bool {
        self.published_count == self.candidates.len()
    }

    #[inline]
    #[must_use]
    pub(crate) fn canonical_binding_stamp(
        &self,
        id: PlannedMaterialCandidateId,
    ) -> Option<CanonicalMaterialBindingStamp> {
        self.candidates
            .get(id.index())
            .and_then(|candidate| candidate.canonical_binding_stamp)
    }

    pub(crate) fn shared_storage_stamp(
        &self,
        id: PlannedMaterialCandidateId,
    ) -> Option<&SharedStorageMaterialStamp> {
        self.candidates
            .get(id.index())
            .and_then(|candidate| candidate.shared_storage_stamp.as_ref())
    }

    #[cfg(test)]
    pub(crate) fn reuses_existing(&self, id: PlannedMaterialCandidateId) -> bool {
        self.candidates.get(id.index()).is_some_and(|candidate| {
            matches!(
                candidate.source,
                PlannedMaterialCandidateSource::Existing { .. }
            )
        })
    }

    #[cfg(test)]
    pub(crate) fn used_canonical_fast_path(&self, id: PlannedMaterialCandidateId) -> bool {
        self.candidates
            .get(id.index())
            .is_some_and(|candidate| candidate.canonical_fast_path)
    }

    pub(crate) fn clear(&mut self) {
        self.private_materials.clear();
        self.candidates.clear();
        self.published_count = 0;
    }

    #[inline]
    #[must_use]
    pub(crate) fn active_bytes(&self) -> usize {
        self.candidates
            .len()
            .saturating_mul(size_of::<PlannedMaterialCandidate>())
            .saturating_add(
                self.private_materials
                    .len()
                    .saturating_mul(size_of::<Option<Box<GpuMaterial>>>()),
            )
            .saturating_add(self.private_owner_bytes())
    }

    #[inline]
    #[must_use]
    pub(crate) fn retained_bytes(&self) -> usize {
        self.candidates
            .capacity()
            .saturating_mul(size_of::<PlannedMaterialCandidate>())
            .saturating_add(
                self.private_materials
                    .capacity()
                    .saturating_mul(size_of::<Option<Box<GpuMaterial>>>()),
            )
            .saturating_add(self.private_owner_bytes())
    }

    #[inline]
    #[must_use]
    pub(crate) const fn baseline_bytes() -> usize {
        PLANNED_MATERIAL_CANDIDATE_BASELINE.saturating_mul(
            size_of::<PlannedMaterialCandidate>() + size_of::<Option<Box<GpuMaterial>>>(),
        )
    }

    #[inline]
    fn private_owner_bytes(&self) -> usize {
        self.private_materials
            .iter()
            .filter(|owner| owner.is_some())
            .count()
            .saturating_mul(size_of::<GpuMaterial>())
    }

    pub(crate) fn trim_capacity(&mut self, target_bytes: usize, retained_bytes: usize) {
        assert!(
            self.is_empty(),
            "live material candidates cannot be trimmed"
        );
        if retained_bytes == 0 || target_bytes >= retained_bytes {
            return;
        }
        let target = |capacity: usize| {
            let proportional = ((capacity as u128) * (target_bytes as u128))
                .div_ceil(retained_bytes as u128)
                .min(usize::MAX as u128) as usize;
            proportional
                .max(PLANNED_MATERIAL_CANDIDATE_BASELINE)
                .min(capacity)
        };
        self.candidates
            .shrink_to(target(self.candidates.capacity()));
        self.private_materials
            .shrink_to(target(self.private_materials.capacity()));
    }

    fn push(
        &mut self,
        handle: MaterialHandle,
        asset_version: u32,
        asset_identity: u64,
        material_version: u64,
        has_pending_textures: bool,
        source: PlannedMaterialCandidateSource,
    ) -> PlannedMaterialCandidateId {
        self.push_with_stamp(
            handle,
            asset_version,
            asset_identity,
            material_version,
            has_pending_textures,
            None,
            source,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn push_with_stamp(
        &mut self,
        handle: MaterialHandle,
        asset_version: u32,
        asset_identity: u64,
        material_version: u64,
        has_pending_textures: bool,
        canonical_binding_stamp: Option<CanonicalMaterialBindingStamp>,
        source: PlannedMaterialCandidateSource,
    ) -> PlannedMaterialCandidateId {
        assert!(
            self.published_count == 0,
            "planned material candidates cannot be staged after publication"
        );
        let id = PlannedMaterialCandidateId::from_index(self.candidates.len());
        self.candidates.push(PlannedMaterialCandidate {
            handle,
            asset_version,
            asset_identity,
            material_version,
            has_pending_textures,
            canonical_binding_stamp,
            shared_storage_stamp: None,
            source,
            result: None,
            #[cfg(test)]
            canonical_fast_path: false,
        });
        id
    }

    fn push_unavailable(
        &mut self,
        handle: MaterialHandle,
        asset_version: u32,
        asset_identity: u64,
        material_version: u64,
    ) -> PlannedMaterialCandidateId {
        self.push(
            handle,
            asset_version,
            asset_identity,
            material_version,
            false,
            PlannedMaterialCandidateSource::Unavailable,
        )
    }
}

/// GPU-side material resource
///
/// Uses resource ID tracking for automatic change detection
///
/// # Three-dimensional version tracking separation
///
/// 1. **Resource topology (`BindGroup`)**: Tracked by `resource_ids`
///    - Texture/sampler/Buffer ID changes -> rebuild `BindGroup`
///
/// 2. **Resource content (Buffer Data)**: Tracked by `BufferRef` (external)
///    - Atomic version number changes -> upload Buffer
///
/// 3. **Pipeline state (`RenderPipeline`)**: Tracked by `version`
///    - Depth write/transparency/double-sided rendering changes -> switch Pipeline
pub struct GpuMaterial {
    pub asset_version: u32,
    pub asset_identity: u64,
    pub bind_group: wgpu::BindGroup,
    /// Distinct logical material publication token used by the CAS and draw ordering.
    pub bind_group_id: u64,
    pub(crate) sort_bind_group_id: u64,
    shared_group: Option<Arc<super::Tracked<wgpu::BindGroup>>>,
    pub layout: wgpu::BindGroupLayout,
    pub layout_id: u64,
    /// Diagnostic hash of the canonical layout entries. Exact entry equality,
    /// not this hash, determines layout cache identity.
    pub layout_hash: u64,
    pub binding_wgsl: Arc<str>,
    pub binding_interface_id: super::BindingInterfaceId,
    /// Coherent pipeline state derived for the same exact Material epoch as
    /// this physical Group 1 entry.
    pub(crate) pipeline_snapshot: Arc<MaterialPipelineSnapshot>,
    /// Exact generated binding stamp last accepted by the cache-side CAS.
    /// `None` keeps hand-written custom materials on the generic discovery
    /// path.
    pub(crate) canonical_binding_stamp: Option<CanonicalMaterialBindingStamp>,
    pub(crate) shared_storage_stamp: Option<SharedStorageMaterialStamp>,
    /// Fixed primary-uniform range, independent of contents and texture state.
    uniform_page: Option<Arc<MaterialUniformRegion>>,
    /// Set of physical IDs of all dependent resources (guards `BindGroup` validity)
    pub resource_ids: ResourceIdSet,
    /// Records the Material version when this `GpuMaterial` was generated (for Pipeline cache)
    pub version: u64,
    pub last_used_frame: u64,
    pub last_verified_frame: u64,
}

impl GpuMaterial {
    pub(crate) fn physical_bind_group_id(&self) -> u64 {
        self.shared_group
            .as_ref()
            .map_or(self.bind_group_id, |group| group.id())
    }
}

#[derive(Clone, Hash, PartialEq, Eq)]
pub(super) struct MaterialGroupKey {
    layout_id: u64,
    resources: SmallVec<[u64; 16]>,
    uniform_offset: u64,
    uniform_size: u64,
}

fn same_uniform_region(
    old: Option<&MaterialUniformRegion>,
    new: Option<&MaterialUniformRegion>,
) -> bool {
    match (old, new) {
        // Resident material validation uses the page pool's current logical
        // lease. Bind-group interning separately compares the physical range.
        (Some(old), Some(new)) => std::ptr::eq(old, new),
        (None, None) => true,
        _ => false,
    }
}

impl ResourceManager {
    #[cfg(feature = "rdg_bench_support")]
    pub(crate) const fn benchmark_material_uniform_upload_totals(&self) -> (u64, u64) {
        self.material_uniform_pages.benchmark_upload_totals()
    }
    fn material_uniform_is_exact(
        &self,
        material: &GpuMaterial,
        stamp: CpuBufferStamp,
        physical_id: u64,
    ) -> bool {
        if let Some(region) = &material.uniform_page {
            self.material_uniform_pages.is_exact(
                material.asset_identity,
                stamp,
                region,
                physical_id,
            )
        } else {
            self.resources.buffer_is_exact(stamp, physical_id)
        }
    }

    /// Capture and prepare one graph-owned candidate while this manager stays
    /// exclusively borrowed. The veto callback sees only the frozen recipe;
    /// it can detect shared-buffer conflicts but cannot mutate this manager.
    /// Exact shared proofs stay local to this call, and all postflight/owner
    /// publication gates remain the graph coordinator's responsibility.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn capture_and_prepare_planned_material_candidate(
        &mut self,
        batch: &mut PlannedMaterialCandidateBatch,
        handle: MaterialHandle,
        asset_version: u32,
        asset_identity: u64,
        material_version: u64,
        material: &Material,
        topology: &[TextureSource],
        recipe: &mut PlannedMaterialRecipe,
        textures: &[PlannedMaterialTexture],
        accept_recipe: impl FnOnce(&PlannedMaterialRecipe) -> bool,
    ) -> Result<Option<PlannedMaterialCandidateId>, PlannedMaterialRecipeCaptureError> {
        let (pipeline, canonical, proof) = self
            .exact_material_preparation_cache(
                handle,
                asset_version,
                asset_identity,
                material_version,
                textures,
            )
            .map_or((None, None, None), |(pipeline, canonical, proof)| {
                (Some(pipeline), canonical, proof)
            });
        recipe.capture(
            material,
            material_version,
            topology,
            pipeline,
            canonical,
            proof.as_ref().map(|proof| &proof.cache),
        )?;
        if !accept_recipe(recipe) {
            return Ok(None);
        }
        Ok(Some(self.prepare_planned_material_candidate_impl(
            batch,
            handle,
            asset_version,
            asset_identity,
            material_version,
            (recipe, recipe.captured_storage()),
            textures,
            UniformUpload::ForwardOnly(&recipe.uniform_bytes),
            proof.as_ref(),
        )))
    }

    /// Build one unpublished exact Material candidate from retained CPU state.
    ///
    /// AssetStorage currency is owned by the graph coordinator's batched
    /// pre/postflights. This method performs no asset lookup and never inserts
    /// into the persistent Material cache. Ready Asset Textures must already
    /// have published an exact [`TextureBinding`](super::TextureBinding); an
    /// unavailable dependency retains the legacy lagging/fallback semantics.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_planned_material_candidate(
        &mut self,
        batch: &mut PlannedMaterialCandidateBatch,
        handle: MaterialHandle,
        asset_version: u32,
        asset_identity: u64,
        material_version: u64,
        (recipe, storage): (&PlannedMaterialRecipe, &[SharedBufferSnapshot]),
        textures: &[PlannedMaterialTexture],
    ) -> PlannedMaterialCandidateId {
        self.prepare_planned_material_candidate_impl(
            batch,
            handle,
            asset_version,
            asset_identity,
            material_version,
            (recipe, storage),
            textures,
            UniformUpload::Replayable(&recipe.uniform_bytes),
            None,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_planned_material_candidate_impl(
        &mut self,
        batch: &mut PlannedMaterialCandidateBatch,
        handle: MaterialHandle,
        asset_version: u32,
        asset_identity: u64,
        material_version: u64,
        (recipe, storage): (&PlannedMaterialRecipe, &[SharedBufferSnapshot]),
        textures: &[PlannedMaterialTexture],
        uniform: UniformUpload<'_>,
        proof: Option<&OwnedSharedMaterialProof>,
    ) -> PlannedMaterialCandidateId {
        let shared = recipe.shared_storage.as_ref().map(|snapshot| {
            (
                snapshot,
                SharedStorageMaterialStamp::capture(snapshot.primary, storage),
            )
        });
        let candidate = if recipe.shared_fast_path {
            let (snapshot, stamp) = shared.as_ref().expect("shared fast recipe");
            self.try_prepare_exact_shared_material(
                batch,
                handle,
                asset_version,
                asset_identity,
                material_version,
                snapshot,
                stamp,
                textures,
                proof,
            )
            .unwrap_or_else(|| {
                batch.push_unavailable(handle, asset_version, asset_identity, material_version)
            })
        } else {
            self.prepare_material_recipe_candidate(
                batch,
                handle,
                asset_version,
                asset_identity,
                material_version,
                (recipe, storage),
                textures,
                uniform,
            )
        };
        batch.candidates[candidate.index()].shared_storage_stamp = shared.map(|(_, stamp)| stamp);
        candidate
    }

    #[allow(clippy::too_many_arguments)]
    fn prepare_material_recipe_candidate(
        &mut self,
        batch: &mut PlannedMaterialCandidateBatch,
        handle: MaterialHandle,
        asset_version: u32,
        asset_identity: u64,
        material_version: u64,
        (recipe, storage): (&PlannedMaterialRecipe, &[SharedBufferSnapshot]),
        textures: &[PlannedMaterialTexture],
        uniform: UniformUpload<'_>,
    ) -> PlannedMaterialCandidateId {
        // A retained publication owns the selected payload. Live capture retains
        // its forward-only contract; neither path can draw newer bytes as the old generation.
        for snapshot in recipe.buffers_with_storage(storage) {
            match uniform {
                UniformUpload::Replayable(_) => self.resources.restore_previous_material_buffer(
                    &self.device,
                    &self.queue,
                    snapshot.buffer(),
                    snapshot.bytes(),
                ),
                UniformUpload::ForwardOnly(_)
                    if self
                        .get_gpu_buffer_by_cpu_id(snapshot.buffer().id)
                        .is_some_and(|gpu| {
                            gpu.last_uploaded_version > snapshot.buffer().version
                        }) =>
                {
                    return batch.push_unavailable(
                        handle,
                        asset_version,
                        asset_identity,
                        material_version,
                    );
                }
                UniformUpload::ForwardOnly(_) => {}
            }
        }
        let has_shared_buffers = recipe.buffers_with_storage(storage).next().is_some();
        let canonical_binding_stamp = recipe.canonical_binding_stamp;
        if let Some(stamp) = canonical_binding_stamp
            && let Some(candidate) = self.try_prepare_exact_canonical_material(
                batch,
                handle,
                asset_version,
                asset_identity,
                material_version,
                stamp,
                textures,
            )
        {
            return candidate;
        }

        // A canonical-fast recipe deliberately owns no generic builder or CPU
        // bytes. If its exact resident cache changed after coherent capture,
        // fail closed rather than reopening the Material outside its gate.
        if recipe.canonical_fast_path {
            return batch.push_unavailable(handle, asset_version, asset_identity, material_version);
        }

        // Upload the canonical material uniform before the buffer-only recipe
        // preparation below. Both the primary uniform and custom inline bytes
        // are immutable copies from the already-released publication window.
        let uniform_buffer = recipe
            .uniform_buffer
            .as_ref()
            .expect("generic Material recipe lost its uniform buffer");
        let uniform_page = if let Some(stamp) = recipe.paged_uniform_stamp(storage) {
            match self.material_uniform_pages.prepare(
                &self.device,
                &self.queue,
                asset_identity,
                stamp,
                uniform,
                recipe.share_binding_snapshot && recipe.shared_storage.is_some(),
            ) {
                Ok(region) => region,
                Err(_) => {
                    return batch.push_unavailable(
                        handle,
                        asset_version,
                        asset_identity,
                        material_version,
                    );
                }
            }
        } else {
            None
        };
        if uniform_page.is_none() {
            if let UniformUpload::Replayable(bytes) = uniform {
                self.resources.restore_previous_material_buffer(
                    &self.device,
                    &self.queue,
                    uniform_buffer,
                    bytes,
                );
            }
            self.ensure_buffer_ref(uniform_buffer, &recipe.uniform_bytes);
        }
        // The primary is already uploaded into its exact page range. Do not
        // also create the legacy private uniform for this logical producer.
        for (_, resource) in recipe
            .bindings(storage)
            .skip(usize::from(uniform_page.is_some()))
        {
            match resource {
                FrozenBindingResource::Buffer { buffer, data, .. } => {
                    self.prepare_binding_buffer(buffer, data);
                }
                FrozenBindingResource::SharedBuffer(snapshot) => {
                    self.prepare_shared_binding_buffer(snapshot);
                }
                FrozenBindingResource::Texture(_) => {}
            }
        }

        let has_pending_textures = self.planned_material_has_pending(textures);
        if has_pending_textures
            && !has_shared_buffers
            && self.resources.material(handle).is_some_and(|gpu_mat| {
                gpu_mat.asset_version == asset_version
                    && gpu_mat.asset_identity == asset_identity
                    && gpu_mat.version == material_version
                    && same_uniform_region(gpu_mat.uniform_page.as_deref(), uniform_page.as_deref())
            })
        {
            let expected_bind_group_id = self
                .resources
                .material(handle)
                .expect("exact lagging Material disappeared")
                .bind_group_id;
            return batch.push_with_stamp(
                handle,
                asset_version,
                asset_identity,
                material_version,
                true,
                canonical_binding_stamp,
                PlannedMaterialCandidateSource::Existing {
                    expected_bind_group_id,
                },
            );
        }

        let Some((current_resource_ids, fingerprint_has_pending)) = self
            .planned_binding_resource_ids(
                recipe.bindings(storage),
                textures,
                uniform_page.as_deref(),
            )
        else {
            // A ready plan without its exact TextureBinding indicates that a
            // producer drifted or the required post-DPE materialization order
            // was violated. Never silently bind a stale fallback.
            return batch.push_unavailable(handle, asset_version, asset_identity, material_version);
        };
        debug_assert_eq!(fingerprint_has_pending, has_pending_textures);

        let needs_rebuild_bindgroup = if let Some(gpu_mat) = self.resources.material(handle) {
            let same_asset =
                gpu_mat.asset_version == asset_version && gpu_mat.asset_identity == asset_identity;
            let same_pipeline_state = gpu_mat.version == material_version;
            if has_pending_textures
                && same_asset
                && same_pipeline_state
                && !has_shared_buffers
                && same_uniform_region(gpu_mat.uniform_page.as_deref(), uniform_page.as_deref())
            {
                false
            } else if !same_asset || !same_pipeline_state {
                true
            } else {
                gpu_mat.resource_ids != current_resource_ids
                    || !same_uniform_region(
                        gpu_mat.uniform_page.as_deref(),
                        uniform_page.as_deref(),
                    )
            }
        } else {
            true
        };

        if !needs_rebuild_bindgroup {
            let expected_bind_group_id = self
                .resources
                .material(handle)
                .expect("reusable Material disappeared")
                .bind_group_id;
            return batch.push_with_stamp(
                handle,
                asset_version,
                asset_identity,
                material_version,
                has_pending_textures,
                canonical_binding_stamp,
                PlannedMaterialCandidateSource::Existing {
                    expected_bind_group_id,
                },
            );
        }

        let observed_bind_group_id = self
            .resources
            .material(handle)
            .map(|material| material.bind_group_id);
        let full_builder = recipe.materialize_builder(storage);
        let mut candidate = Box::new(self.build_material_from_builder(
            &full_builder,
            current_resource_ids,
            asset_version,
            asset_identity,
            material_version,
            has_pending_textures,
            Arc::clone(recipe.pipeline_snapshot()),
            canonical_binding_stamp,
            uniform_page,
        ));
        // Moving just the primary uniform between material pages is invisible
        // to shader and routing. Preserve the previous shadow ordering while
        // assigning the rebuilt owner a fresh publication CAS token.
        if recipe.share_binding_snapshot
            && let Some(old) = self.resources.material(handle)
            && (old.asset_version, old.asset_identity, old.version)
                == (asset_version, asset_identity, material_version)
            && old.layout_id == candidate.layout_id
            && old.binding_interface_id == candidate.binding_interface_id
            && old.resource_ids.as_slice().get(1..) == candidate.resource_ids.as_slice().get(1..)
            && old.uniform_page.is_some()
            && candidate.uniform_page.is_some()
        {
            candidate.sort_bind_group_id = old.sort_bind_group_id;
        }
        let private_slot = batch.private_materials.len();
        batch.private_materials.push(Some(candidate));
        batch.push_with_stamp(
            handle,
            asset_version,
            asset_identity,
            material_version,
            has_pending_textures,
            canonical_binding_stamp,
            PlannedMaterialCandidateSource::Rebuild {
                observed_bind_group_id,
                private_slot,
            },
        )
    }

    fn shared_buffers_are_exact(
        &self,
        stamp: &SharedStorageMaterialStamp,
        material: &GpuMaterial,
    ) -> bool {
        let ids = material.resource_ids.as_slice();
        let Some(tail) = ids
            .len()
            .checked_sub(stamp.storage.len() * 2)
            .filter(|&tail| tail >= 1)
        else {
            return false;
        };
        self.material_uniform_is_exact(material, stamp.primary.uniform, ids[0])
            && stamp.storage.iter().enumerate().all(|(i, buffer)| {
                ids[tail + i * 2 + 1] == buffer.size as u64
                    && self.resources.buffer_is_exact(*buffer, ids[tail + i * 2])
            })
    }

    /// A warm shared-storage layout may accept newer contents, but never a new
    /// binding length, allocation, usage or unavailable physical resource.
    #[cfg(test)]
    pub(crate) fn exact_shared_storage_material_cache(
        &self,
        handle: MaterialHandle,
        asset_version: u32,
        asset_identity: u64,
        material_version: u64,
        textures: &[PlannedMaterialTexture],
    ) -> Option<SharedStorageMaterialCache> {
        let material = self.resources.material(handle)?;
        if material.asset_version != asset_version
            || material.asset_identity != asset_identity
            || material.version != material_version
        {
            return None;
        }
        self.shared_storage_material_cache(material, textures)
    }

    fn shared_storage_material_cache(
        &self,
        material: &GpuMaterial,
        textures: &[PlannedMaterialTexture],
    ) -> Option<SharedStorageMaterialCache> {
        let stamp = material.shared_storage_stamp.as_ref()?;
        let ids = material.resource_ids.as_slice();
        let tail = 1 + textures.len() * 2;
        if ids.len() != tail + stamp.storage.len() * 2 {
            return None;
        }
        let uniform_is_settled = if let Some(region) = &material.uniform_page {
            self.material_uniform_pages.is_settled_exact(
                material.asset_identity,
                stamp.primary.uniform,
                region,
                ids[0],
            )
        } else {
            self.resources
                .buffer_is_exact(stamp.primary.uniform, ids[0])
        };
        if !uniform_is_settled {
            return None;
        }
        for (i, texture) in textures.iter().enumerate() {
            let TextureSource::Asset(handle) = texture.source else {
                return None;
            };
            let state = texture.asset?;
            let physical = texture.physical?;
            if state.texture_handle != handle
                || state.ready.is_none()
                || ids[1 + i * 2] != physical.generation_key.allocation
                || ids[2 + i * 2] != physical.sampler_id as u64
            {
                return None;
            }
        }
        let mut cache = SharedStorageMaterialCache {
            stamp: stamp.clone(),
            capacities: SmallVec::new(),
            uploaded_versions: SmallVec::new(),
        };
        for (i, storage) in stamp.storage.iter().enumerate() {
            let gpu = self.get_gpu_buffer_by_cpu_id(storage.id)?;
            if gpu.logical_id != storage.id
                || gpu.id != ids[tail + i * 2]
                || ids[tail + i * 2 + 1] != storage.size as u64
                || gpu.usage != storage.usage
                || gpu.size < storage.size as u64
            {
                return None;
            }
            cache.capacities.push(gpu.size);
            cache.uploaded_versions.push(gpu.last_uploaded_version);
        }
        Some(cache)
    }

    #[allow(clippy::too_many_arguments)]
    fn try_prepare_exact_shared_material(
        &mut self,
        batch: &mut PlannedMaterialCandidateBatch,
        handle: MaterialHandle,
        asset_version: u32,
        asset_identity: u64,
        material_version: u64,
        snapshot: &SharedStorageMaterialBindingSnapshot,
        incoming: &SharedStorageMaterialStamp,
        textures: &[PlannedMaterialTexture],
        proof: Option<&OwnedSharedMaterialProof>,
    ) -> Option<PlannedMaterialCandidateId> {
        let (expected_bind_group_id, uniform_id, storage_ids, private_uniform) = {
            let material = self.resources.material(handle)?;
            if material.asset_version != asset_version
                || material.asset_identity != asset_identity
                || material.version != material_version
            {
                return None;
            }
            // The owned capture already compared this frozen snapshot with
            // this proof to select the shared fast path. The manager stayed
            // exclusively borrowed since then. External candidates still
            // perform the independent physical proof here.
            let exact = if let Some(proof) = proof {
                proof.matches(handle, material)
            } else {
                self.shared_storage_material_cache(material, textures)?
                    .accepts(snapshot)
            };
            if !exact {
                return None;
            }
            let ids = material.resource_ids.as_slice();
            let tail = 1 + textures.len() * 2;
            let storage_ids: SmallVec<[u64; 2]> = (0..incoming.storage.len())
                .map(|i| ids[tail + i * 2])
                .collect();
            (
                material.bind_group_id,
                ids[0],
                storage_ids,
                material.uniform_page.is_none(),
            )
        };
        if private_uniform
            && !self.resources.touch_buffer_if_exact(
                incoming.primary.uniform,
                uniform_id,
                self.frame_index,
            )
        {
            return None;
        }
        for ((snapshot, stamp), physical_id) in snapshot
            .storage
            .iter()
            .zip(&incoming.storage)
            .zip(storage_ids)
        {
            // Most materials in this batch reference an already uploaded
            // shared generation. Touch the exact allocation once on a hit.
            if self
                .resources
                .touch_buffer_if_exact(*stamp, physical_id, self.frame_index)
            {
                continue;
            }
            let (_, uploaded) = self.ensure_buffer_ref(snapshot.buffer(), snapshot.bytes());
            if uploaded.resource_id != physical_id
                || !self
                    .resources
                    .touch_buffer_if_exact(*stamp, physical_id, self.frame_index)
            {
                return None;
            }
        }
        Some(batch.push_with_stamp(
            handle,
            asset_version,
            asset_identity,
            material_version,
            false,
            None,
            PlannedMaterialCandidateSource::Existing {
                expected_bind_group_id,
            },
        ))
    }

    /// Exact resident path for macro-generated material bindings.
    ///
    /// The canonical producer has already materialized every ready Asset
    /// Texture and exported its physical token into the owner batch. Matching
    /// those tokens and the exact uniform stamp against the persistent Group 1
    /// fingerprint makes rebuilding a ResourceBuilder redundant. Hand-written
    /// custom materials never enter this path.
    #[allow(clippy::too_many_arguments)]
    fn try_prepare_exact_canonical_material(
        &mut self,
        batch: &mut PlannedMaterialCandidateBatch,
        handle: MaterialHandle,
        asset_version: u32,
        asset_identity: u64,
        material_version: u64,
        stamp: CanonicalMaterialBindingStamp,
        textures: &[PlannedMaterialTexture],
    ) -> Option<PlannedMaterialCandidateId> {
        let (expected_bind_group_id, uniform_physical_id, private_uniform) = {
            let gpu_material = self.resources.material(handle)?;
            if (gpu_material.asset_version, gpu_material.asset_identity)
                != (asset_version, asset_identity)
                || gpu_material.version != material_version
                || gpu_material.canonical_binding_stamp != Some(stamp)
            {
                return None;
            }

            let resource_ids = gpu_material.resource_ids.as_slice();
            if resource_ids.len() != 1 + textures.len().saturating_mul(2) {
                return None;
            }
            if gpu_material.uniform_page.is_some()
                && !self.material_uniform_is_exact(gpu_material, stamp.uniform, resource_ids[0])
            {
                return None;
            }
            for (index, texture) in textures.iter().enumerate() {
                let TextureSource::Asset(handle) = texture.source else {
                    return None;
                };
                let state = texture.asset?;
                if state.texture_handle != handle || state.ready.is_none() {
                    return None;
                }
                let physical = texture.physical?;
                let resource_index = 1 + index * 2;
                if resource_ids[resource_index] != physical.generation_key.allocation
                    || resource_ids[resource_index + 1] != physical.sampler_id as u64
                {
                    return None;
                }
            }
            (
                gpu_material.bind_group_id,
                resource_ids[0],
                gpu_material.uniform_page.is_none(),
            )
        };

        if private_uniform
            && !self.resources.touch_buffer_if_exact(
                stamp.uniform,
                uniform_physical_id,
                self.frame_index,
            )
        {
            return None;
        }

        let candidate = batch.push_with_stamp(
            handle,
            asset_version,
            asset_identity,
            material_version,
            false,
            Some(stamp),
            PlannedMaterialCandidateSource::Existing {
                expected_bind_group_id,
            },
        );
        #[cfg(test)]
        {
            batch.candidates[candidate.index()].canonical_fast_path = true;
        }
        Some(candidate)
    }

    /// Reserve compact logical slots and dense fresh-owner capacity before
    /// opening the bounded AssetStorage publication gate.
    ///
    /// Only rebuild candidates that survived the owner-local postflight need
    /// reservations. Obsolete handle generations are retired here, outside
    /// the gate; final publication then performs no allocation or destruction.
    pub(crate) fn reserve_planned_material_candidate_slots(
        &mut self,
        batch: &PlannedMaterialCandidateBatch,
        current: &mut [bool],
    ) {
        assert_eq!(
            batch.candidates.len(),
            current.len(),
            "Material reservation bits must match candidate count"
        );
        let additional_slots = batch
            .candidates
            .iter()
            .zip(current.iter())
            .filter(|(candidate, current)| {
                **current
                    && matches!(
                        candidate.source,
                        PlannedMaterialCandidateSource::Rebuild { .. }
                    )
                    && !self.resources.material_slot_exists(candidate.handle)
            })
            .count();
        self.resources.reserve_material_slots(additional_slots);

        for (candidate, current) in batch.candidates.iter().zip(current) {
            if *current
                && matches!(
                    candidate.source,
                    PlannedMaterialCandidateSource::Rebuild { .. }
                )
                && !self.resources.reserve_material_slot(candidate.handle)
            {
                *current = false;
            }
        }
    }

    /// Publish only final-current Material candidates under a cache-side CAS.
    /// Equivalent exact winners are reused; a conflicting cache mutation is
    /// never overwritten by a stale graph attempt.
    #[cfg(test)]
    pub(crate) fn publish_planned_material_candidates(
        &mut self,
        batch: &mut PlannedMaterialCandidateBatch,
        current: &[bool],
    ) {
        assert!(
            batch.published_count == 0,
            "planned material candidate batch may be published only once"
        );
        assert_eq!(
            batch.candidates.len(),
            current.len(),
            "Material postflight bits must match candidate count"
        );
        let mut reservable = current.to_vec();
        self.reserve_planned_material_candidate_slots(batch, &mut reservable);
        for (index, is_current) in reservable.iter().copied().enumerate() {
            self.publish_planned_material_candidate_impl(
                batch,
                PlannedMaterialCandidateId::from_index(index),
                is_current,
            );
        }
    }

    /// Publish one candidate while the caller's exact Material snapshot is
    /// still protected by its bounded AssetStorage read guard.
    ///
    /// The first call seals the batch against additional staging. Distinct
    /// candidate IDs may then be published in stable chunk order; publishing
    /// the same ID twice is a contract violation.
    pub(crate) fn publish_planned_material_candidate(
        &mut self,
        batch: &mut PlannedMaterialCandidateBatch,
        id: PlannedMaterialCandidateId,
        is_current: bool,
    ) -> bool {
        self.publish_planned_material_candidate_impl(batch, id, is_current)
    }

    fn publish_planned_material_candidate_impl(
        &mut self,
        batch: &mut PlannedMaterialCandidateBatch,
        id: PlannedMaterialCandidateId,
        is_current: bool,
    ) -> bool {
        let index = id.index();
        let candidate = batch
            .candidates
            .get_mut(index)
            .expect("planned Material candidate ID is invalid");
        assert!(
            candidate.result.is_none(),
            "planned Material candidate was already published"
        );
        let exact_cache = |gpu_mat: &GpuMaterial| {
            gpu_mat.asset_version == candidate.asset_version
                && gpu_mat.asset_identity == candidate.asset_identity
                && gpu_mat.version == candidate.material_version
        };
        let shared_is_current = candidate.shared_storage_stamp.as_ref().is_none_or(|stamp| {
            let material = match candidate.source {
                PlannedMaterialCandidateSource::Existing { .. } => {
                    self.resources.material(candidate.handle)
                }
                PlannedMaterialCandidateSource::Rebuild { private_slot, .. } => {
                    batch.private_materials[private_slot].as_deref()
                }
                PlannedMaterialCandidateSource::Unavailable => None,
            };
            material.is_some_and(|material| self.shared_buffers_are_exact(stamp, material))
        });
        let accepted = if is_current && shared_is_current {
            match candidate.source {
                PlannedMaterialCandidateSource::Unavailable => false,
                PlannedMaterialCandidateSource::Existing {
                    expected_bind_group_id,
                } => self
                    .resources
                    .material(candidate.handle)
                    .is_some_and(|gpu_mat| {
                        exact_cache(gpu_mat) && gpu_mat.bind_group_id == expected_bind_group_id
                    }),
                PlannedMaterialCandidateSource::Rebuild {
                    observed_bind_group_id,
                    private_slot,
                } => {
                    let private = batch.private_materials[private_slot]
                        .as_ref()
                        .expect("Material rebuild candidate owner is missing");
                    let exact_winner =
                        self.resources
                            .material(candidate.handle)
                            .is_some_and(|gpu_mat| {
                                exact_cache(gpu_mat)
                                    && gpu_mat.resource_ids == private.resource_ids
                                    && gpu_mat.layout_id == private.layout_id
                                    && gpu_mat.binding_interface_id == private.binding_interface_id
                                    && same_uniform_region(
                                        gpu_mat.uniform_page.as_deref(),
                                        private.uniform_page.as_deref(),
                                    )
                            });
                    if exact_winner {
                        true
                    } else if self
                        .resources
                        .material(candidate.handle)
                        .map(|gpu_mat| gpu_mat.bind_group_id)
                        == observed_bind_group_id
                    {
                        let private = batch.private_materials[private_slot]
                            .take()
                            .expect("Material rebuild candidate was already published");
                        match self.resources.try_swap_material(candidate.handle, private) {
                            Ok(retired) => {
                                // Defer old WGPU-owner destruction until the
                                // candidate batch is cleared outside the
                                // publication guard.
                                batch.private_materials[private_slot] = retired;
                                true
                            }
                            Err(private) => {
                                // A later reservation for the same slot index
                                // may have displaced this generation. Preserve
                                // the unpublished owner and reject it instead
                                // of panicking or overwriting the newer slot.
                                batch.private_materials[private_slot] = Some(private);
                                false
                            }
                        }
                    } else {
                        false
                    }
                }
            }
        } else {
            false
        };

        if accepted {
            let gpu_mat = self
                .resources
                .material_mut(candidate.handle)
                .expect("published Material candidate has no cache entry");
            debug_assert!(exact_cache(gpu_mat));
            gpu_mat.canonical_binding_stamp = candidate.canonical_binding_stamp;
            gpu_mat.shared_storage_stamp = candidate.shared_storage_stamp.take();
            gpu_mat.last_used_frame = self.frame_index;
            if !candidate.has_pending_textures {
                gpu_mat.last_verified_frame = self.frame_index;
            }
        }
        candidate.result = Some(accepted);
        batch.published_count += 1;
        accepted
    }

    /// Fingerprint the exact physical resources selected by a planned binding
    /// recipe. This follows the actual builder order and therefore includes
    /// custom material buffers as well as texture/sampler pairs.
    fn planned_binding_resource_ids<'a>(
        &self,
        bindings: impl ExactSizeIterator<Item = (&'a PlannedMaterialBinding, FrozenBindingResource<'a>)>,
        textures: &[PlannedMaterialTexture],
        primary_uniform: Option<&MaterialUniformRegion>,
    ) -> Option<(ResourceIdSet, bool)> {
        let mut ids = ResourceIdSet::with_capacity(bindings.len() * 2);
        let mut texture_index = 0usize;
        let mut has_pending = false;

        for (index, (binding, resource)) in bindings.enumerate() {
            match resource {
                FrozenBindingResource::Buffer { buffer, .. } => {
                    ids.push(
                        if index == 0
                            && let Some(primary) = primary_uniform
                        {
                            primary.physical_id()
                        } else {
                            self.get_gpu_buffer_by_cpu_id(buffer.id())?.id
                        },
                    );
                }
                FrozenBindingResource::SharedBuffer(snapshot) => {
                    ids.push(self.get_gpu_buffer_by_cpu_id(snapshot.buffer().id())?.id);
                    // Shrink retains GPU capacity but changes the bound runtime
                    // array length. Rebuild the BG even if physical id is stable.
                    ids.push(snapshot.buffer().size as u64);
                }
                FrozenBindingResource::Texture(source) => {
                    let planned = source.as_ref().map(|source| {
                        let planned = textures.get(texture_index)?;
                        texture_index += 1;
                        (planned.source == *source).then_some(planned)
                    });
                    let planned = match planned {
                        Some(Some(planned)) => Some(planned),
                        Some(None) => return None,
                        None => None,
                    };

                    match source {
                        Some(TextureSource::Asset(handle)) => {
                            let plan = planned?;
                            let state = plan.asset?;
                            if state.ready.is_some_and(|snapshot| {
                                !self.asset_texture_binding_matches_snapshot(snapshot)
                            }) {
                                return None;
                            }
                            if state.ready.is_none()
                                && *handle != myth_assets::TextureHandle::dummy_env_map()
                            {
                                has_pending = true;
                            }
                        }
                        Some(TextureSource::Attachment(id, _))
                            if self.internal_textures.get(*id).is_none() =>
                        {
                            has_pending = true;
                        }
                        Some(TextureSource::Attachment(_, _)) | None => {}
                    }
                    let (_, view_id) =
                        self.resolve_binding_texture_view(source.as_ref(), &binding.desc)?;
                    if let Some(TextureSource::Asset(handle)) = source
                        && let Some(snapshot) = planned.and_then(|plan| plan.asset)?.ready
                    {
                        let exact_view = self.resources.texture_binding(*handle)?.view_id;
                        debug_assert!(self.asset_texture_binding_matches_snapshot(snapshot));
                        if view_id != exact_view {
                            return None;
                        }
                    }
                    ids.push(view_id);

                    let sampler_id = match source {
                        Some(TextureSource::Asset(handle)) => self
                            .resources
                            .texture_binding(*handle)
                            .map(|binding| binding.sampler_id as u64),
                        _ => None,
                    }
                    .unwrap_or_else(|| match &binding.desc {
                        BindingDesc::Texture {
                            sampler_binding_type: wgpu::SamplerBindingType::Comparison,
                            ..
                        } => self.system_textures.shadow_compare_sampler.id(),
                        BindingDesc::Texture { .. } => {
                            self.sampler_registry.default_sampler().0 as u64
                        }
                        BindingDesc::Buffer { .. } => unreachable!(),
                    });
                    ids.push(sampler_id);
                }
            }
        }
        (texture_index == textures.len()).then_some((ids, has_pending))
    }

    fn planned_material_has_pending(&self, textures: &[PlannedMaterialTexture]) -> bool {
        textures.iter().any(|texture| match texture.source {
            TextureSource::Asset(handle) => {
                handle != myth_assets::TextureHandle::dummy_env_map()
                    && texture.asset.is_none_or(|state| state.ready.is_none())
            }
            TextureSource::Attachment(id, _) => self.internal_textures.get(id).is_none(),
        })
    }

    /// Build a candidate from an already prepared exact binding recipe.
    /// Callers decide when its logical snapshot is safe to publish.
    #[allow(clippy::too_many_arguments)]
    fn build_material_from_builder(
        &mut self,
        builder: &ResourceBuilder<'_>,
        resource_ids: ResourceIdSet,
        asset_version: u32,
        asset_identity: u64,
        material_version: u64,
        has_pending_textures: bool,
        pipeline_snapshot: Arc<MaterialPipelineSnapshot>,
        canonical_binding_stamp: Option<CanonicalMaterialBindingStamp>,
        uniform_page: Option<Arc<MaterialUniformRegion>>,
    ) -> GpuMaterial {
        // Compute hash of layout entries
        let layout_entries = builder.generate_layout_entries();
        let layout_hash = hash_layout_entries(&layout_entries);

        // Layout identity comes from exact entry-vector equality in the
        // canonical cache. `layout_hash` remains diagnostic metadata only and
        // is never a correctness condition for WGPU layout reuse.
        let (layout, layout_id) = self.get_or_create_layout(&layout_entries);

        // An immutable region is only issued for an opt-in, verified shared
        // recipe: one complete primary uniform, texture/sampler pairs and whole
        // shared-buffer ranges. The ordered resource IDs include storage sizes.
        let shared_key = uniform_page
            .as_ref()
            .filter(|region| region.immutable() && !has_pending_textures)
            .map(|region| MaterialGroupKey {
                layout_id,
                resources: SmallVec::from_slice(resource_ids.as_slice()),
                uniform_offset: region.offset,
                uniform_size: region.size,
            });
        let (bind_group, bg_id, shared_group) = if let Some(key) = shared_key {
            if let Some(shared) = self
                .material_groups
                .get(&key)
                .and_then(std::sync::Weak::upgrade)
            {
                (
                    (**shared).clone(),
                    super::generate_gpu_resource_id(),
                    Some(shared),
                )
            } else {
                let (group, id) =
                    self.create_material_bind_group(&layout, builder, uniform_page.as_deref());
                let shared = Arc::new(super::Tracked::with_id(group.clone(), id));
                self.material_groups.insert(key, Arc::downgrade(&shared));
                (group, id, Some(shared))
            }
        } else {
            let (group, id) =
                self.create_material_bind_group(&layout, builder, uniform_page.as_deref());
            (group, id, None)
        };
        let binding_wgsl: Arc<str> = builder.generate_wgsl(1).into();
        let binding_interface_id = self
            .bind_groups
            .intern_binding_interface(layout_id, &binding_wgsl);

        GpuMaterial {
            asset_version,
            asset_identity,
            bind_group,
            bind_group_id: bg_id,
            sort_bind_group_id: bg_id,
            shared_group,
            layout,
            layout_id,
            layout_hash,
            binding_wgsl,
            binding_interface_id,
            pipeline_snapshot,
            canonical_binding_stamp,
            shared_storage_stamp: None,
            uniform_page,
            resource_ids,
            version: material_version,
            last_used_frame: self.frame_index,
            last_verified_frame: if has_pending_textures {
                self.frame_index.wrapping_sub(1)
            } else {
                self.frame_index
            },
        }
    }

    pub fn get_material(&self, handle: MaterialHandle) -> Option<&GpuMaterial> {
        self.resources.material(handle)
    }

    /// Qualify both binding shapes from one exact resident Material lookup.
    /// These are capture hints only; candidate preparation and the final
    /// publication barriers still independently validate their live inputs.
    #[must_use]
    fn exact_material_preparation_cache(
        &self,
        handle: MaterialHandle,
        asset_version: u32,
        asset_identity: u64,
        material_version: u64,
        textures: &[PlannedMaterialTexture],
    ) -> Option<(
        Arc<MaterialPipelineSnapshot>,
        Option<CanonicalMaterialBindingStamp>,
        Option<OwnedSharedMaterialProof>,
    )> {
        self.resources.material(handle).and_then(|material| {
            (material.asset_version == asset_version
                && material.asset_identity == asset_identity
                && material.version == material_version)
                .then(|| {
                    (
                        Arc::clone(&material.pipeline_snapshot),
                        self.canonical_material_cache_stamp(material, textures),
                        self.shared_storage_material_cache(material, textures)
                            .map(|cache| OwnedSharedMaterialProof {
                                handle,
                                asset_version,
                                asset_identity,
                                material_version,
                                bind_group_id: material.bind_group_id,
                                cache,
                            }),
                    )
                })
        })
    }

    fn canonical_material_cache_stamp(
        &self,
        material: &GpuMaterial,
        textures: &[PlannedMaterialTexture],
    ) -> Option<CanonicalMaterialBindingStamp> {
        let stamp = material.canonical_binding_stamp?;
        let ids = material.resource_ids.as_slice();
        // Independent Buffer TTL or Texture rematerialization may require a
        // new Group 1 even when the Material topology epoch is unchanged.
        if ids.len() != 1 + textures.len().saturating_mul(2)
            || !self.material_uniform_is_exact(material, stamp.uniform, ids[0])
        {
            return None;
        }
        for (index, texture) in textures.iter().enumerate() {
            let TextureSource::Asset(handle) = texture.source else {
                return None;
            };
            let state = texture.asset?;
            let physical = texture.physical?;
            if state.texture_handle != handle
                || state.ready.is_none()
                || ids[1 + index * 2] != physical.generation_key.allocation
                || ids[2 + index * 2] != physical.sampler_id as u64
            {
                return None;
            }
        }
        Some(stamp)
    }

    #[cfg(test)]
    pub(crate) fn exact_material_recipe_cache(
        &self,
        handle: MaterialHandle,
        asset_version: u32,
        asset_identity: u64,
        material_version: u64,
        textures: &[PlannedMaterialTexture],
    ) -> Option<(
        Arc<MaterialPipelineSnapshot>,
        Option<CanonicalMaterialBindingStamp>,
    )> {
        self.exact_material_preparation_cache(
            handle,
            asset_version,
            asset_identity,
            material_version,
            textures,
        )
        .map(|(pipeline, canonical, _)| (pipeline, canonical))
    }
}

#[cfg(test)]
#[path = "material_shared_storage_tests.rs"]
mod shared_storage_tests;

#[cfg(test)]
#[path = "material_uniform_page_tests.rs"]
mod uniform_page_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::{RendererInitConfig, RendererSettings};
    use crate::test_support::SharedTestContext as WgpuContext;
    use slotmap::KeyData;

    #[myth_resources::myth_material(
        shader = "test/custom_coverage",
        shader_template_src = "// color template",
        depth_shader_template_src = "// depth template"
    )]
    struct CoverageFixtureMaterial {
        #[uniform]
        threshold: f32,
    }

    #[test]
    fn raster_policy_is_frozen_with_the_material_pipeline_snapshot() {
        let custom = Material::new_custom(CoverageFixtureMaterial::default());
        let before = MaterialPipelineSnapshot::capture(&custom);
        let concrete = custom.as_custom::<CoverageFixtureMaterial>().unwrap();
        {
            let mut policy = concrete.pipeline_overrides_mut();
            policy.depth_compare = Some(wgpu::CompareFunction::GreaterEqual);
            policy.transparent_sort_bias = Some(-60000.0);
            policy.raster_depth_bias = Some(wgpu::DepthBiasState {
                constant: 32768,
                slope_scale: 0.5,
                clamp: 0.25,
            });
        }
        let after = MaterialPipelineSnapshot::capture(&custom);
        assert_eq!(before.overrides(), MaterialPipelineOverrides::default());
        assert!(before.writes_scene_depth());
        assert_eq!(
            after.overrides().depth_compare,
            Some(wgpu::CompareFunction::GreaterEqual)
        );
        assert_eq!(after.overrides().transparent_sort_bias, Some(-60000.0));
        assert_eq!(
            after.overrides().resolved_raster_depth_bias().constant,
            32768
        );
        assert_eq!(before.overrides().resolved_raster_depth_bias().constant, 0);
        assert!(after.writes_scene_depth());
        concrete.settings_mut().depth_write = false;
        let sky = MaterialPipelineSnapshot::capture(&custom);
        assert!(!sky.writes_scene_depth());
    }

    #[test]
    fn custom_depth_source_is_captured_and_has_an_independent_cache_identity() {
        let custom = Material::new_custom(CoverageFixtureMaterial::default());
        let snapshot = MaterialPipelineSnapshot::capture(&custom);
        let built_in = MaterialPipelineSnapshot::capture(&Material::new_unlit(glam::Vec4::ONE));
        let manager = crate::pipeline::ShaderManager::new();
        let custom_identity = manager.source_identity_hash(snapshot.depth_shader_source());
        assert_eq!(snapshot.depth_shader_identity(&manager), custom_identity);
        assert_eq!(
            snapshot.depth_shader_identity(&manager),
            snapshot.depth_shader_template_identity.unwrap()
        );
        assert_ne!(
            custom_identity,
            manager.source_identity_hash(built_in.depth_shader_source())
        );
        assert_ne!(
            custom_identity,
            manager.source_identity_hash(crate::pipeline::ShaderSource::Inline {
                name: snapshot.shader_name(),
                source: snapshot.shader_template().unwrap(),
                mode: snapshot.shader_template_mode(),
            })
        );
        assert!(matches!(
            snapshot.depth_shader_source(),
            crate::pipeline::ShaderSource::Inline {
                source: "// depth template",
                ..
            }
        ));
    }

    #[test]
    fn main_shader_identity_keeps_inline_sources_and_observes_named_overrides() {
        let custom = Material::new_custom(CoverageFixtureMaterial::default());
        let inline = MaterialPipelineSnapshot::capture(&custom);
        let named = MaterialPipelineSnapshot::capture(&Material::new_unlit(glam::Vec4::ONE));
        let mut manager = crate::pipeline::ShaderManager::new();
        let inline_source = crate::pipeline::ShaderSource::Inline {
            name: inline.shader_name(),
            source: inline.shader_template().unwrap(),
            mode: inline.shader_template_mode(),
        };
        let inline_identity = manager.source_identity_hash(inline_source);
        let named_identity = named.shader_identity(&manager);
        assert_eq!(inline.shader_identity(&manager), inline_identity);

        manager.register_template(
            inline.shader_name(),
            "// override with the same inline name",
        );
        manager.register_template(named.shader_name(), "// changed named source");
        assert_eq!(inline.shader_identity(&manager), inline_identity);
        assert_ne!(named.shader_identity(&manager), named_identity);
        assert_eq!(
            named.shader_identity(&manager),
            manager.source_identity_hash(crate::pipeline::ShaderSource::File(named.shader_name()))
        );
    }

    const ASSET_VERSION: u32 = 7;
    const ASSET_IDENTITY: u64 = 11;
    const MATERIAL_VERSION: u64 = 13;

    fn test_resource_manager() -> ResourceManager {
        let wgpu = pollster::block_on(WgpuContext::new_headless(
            &RendererInitConfig::default(),
            &RendererSettings::default(),
            8,
            8,
            None,
        ))
        .expect("headless GPU context required");
        ResourceManager::new(wgpu.device.clone(), wgpu.queue.clone(), 1)
    }

    fn test_material_handle(index: u32) -> MaterialHandle {
        test_material_handle_generation(index, 1)
    }

    fn test_material_handle_generation(index: u32, generation: u32) -> MaterialHandle {
        MaterialHandle::from(KeyData::from_ffi(
            (u64::from(generation) << 32) | u64::from(index),
        ))
    }

    fn resource_ids(ids: &[u64]) -> ResourceIdSet {
        let mut result = ResourceIdSet::with_capacity(ids.len());
        for &id in ids {
            result.push(id);
        }
        result
    }

    fn test_pipeline_snapshot() -> Arc<MaterialPipelineSnapshot> {
        Arc::new(MaterialPipelineSnapshot::capture(&Material::new_unlit(
            glam::Vec4::ONE,
        )))
    }

    fn build_gpu_material(resources: &mut ResourceManager, ids: &[u64]) -> GpuMaterial {
        resources.build_material_from_builder(
            &ResourceBuilder::new(),
            resource_ids(ids),
            ASSET_VERSION,
            ASSET_IDENTITY,
            MATERIAL_VERSION,
            false,
            test_pipeline_snapshot(),
            None,
            None,
        )
    }

    fn clone_gpu_material(source: &GpuMaterial, bind_group_id: u64) -> GpuMaterial {
        GpuMaterial {
            asset_version: source.asset_version,
            asset_identity: source.asset_identity,
            bind_group: source.bind_group.clone(),
            bind_group_id,
            sort_bind_group_id: source.sort_bind_group_id,
            shared_group: source.shared_group.clone(),
            layout: source.layout.clone(),
            layout_id: source.layout_id,
            layout_hash: source.layout_hash,
            binding_wgsl: Arc::clone(&source.binding_wgsl),
            binding_interface_id: source.binding_interface_id,
            pipeline_snapshot: Arc::clone(&source.pipeline_snapshot),
            canonical_binding_stamp: source.canonical_binding_stamp,
            shared_storage_stamp: source.shared_storage_stamp.clone(),
            uniform_page: source.uniform_page.clone(),
            resource_ids: source.resource_ids.clone(),
            version: source.version,
            last_used_frame: source.last_used_frame,
            last_verified_frame: source.last_verified_frame,
        }
    }

    fn stage_rebuild(
        resources: &mut ResourceManager,
        batch: &mut PlannedMaterialCandidateBatch,
        handle: MaterialHandle,
        ids: &[u64],
        observed_bind_group_id: Option<u64>,
    ) -> PlannedMaterialCandidateId {
        let private_slot = batch.private_materials.len();
        batch
            .private_materials
            .push(Some(Box::new(build_gpu_material(resources, ids))));
        batch.push(
            handle,
            ASSET_VERSION,
            ASSET_IDENTITY,
            MATERIAL_VERSION,
            false,
            PlannedMaterialCandidateSource::Rebuild {
                observed_bind_group_id,
                private_slot,
            },
        )
    }

    #[test]
    fn publication_cas_preserves_epoch_and_physical_resource_coherence() {
        let mut resources = test_resource_manager();

        // An independently prepared but physically equivalent winner is reused.
        let equivalent_handle = test_material_handle(1);
        let mut equivalent_batch = PlannedMaterialCandidateBatch::new();
        let equivalent_candidate = stage_rebuild(
            &mut resources,
            &mut equivalent_batch,
            equivalent_handle,
            &[101, 102],
            None,
        );
        let private = equivalent_batch.private_materials[0]
            .as_ref()
            .expect("private candidate missing");
        let winner_bind_group_id = private.bind_group_id.wrapping_add(10_000);
        resources.resources.insert_material(
            equivalent_handle,
            clone_gpu_material(private, winner_bind_group_id),
        );

        resources.publish_planned_material_candidates(&mut equivalent_batch, &[true]);

        assert!(equivalent_batch.result(equivalent_candidate));
        assert_eq!(
            resources
                .get_material(equivalent_handle)
                .expect("equivalent winner disappeared")
                .bind_group_id,
            winner_bind_group_id
        );
        assert!(equivalent_batch.private_materials[0].is_some());

        // A winner from a different physical recipe, asset identity, or Material
        // epoch must never be mistaken for the candidate's coherent generation.
        for drift in 0..3_u32 {
            let handle = test_material_handle(10 + drift);
            let mut batch = PlannedMaterialCandidateBatch::new();
            let candidate = stage_rebuild(
                &mut resources,
                &mut batch,
                handle,
                &[200 + u64::from(drift)],
                None,
            );
            let private = batch.private_materials[0]
                .as_ref()
                .expect("private candidate missing");
            let mut conflicting = clone_gpu_material(private, private.bind_group_id + 10_000);
            match drift {
                0 => conflicting.resource_ids = resource_ids(&[999]),
                1 => conflicting.asset_identity += 1,
                2 => conflicting.version += 1,
                _ => unreachable!(),
            }
            let conflicting_bind_group_id = conflicting.bind_group_id;
            resources.resources.insert_material(handle, conflicting);

            resources.publish_planned_material_candidates(&mut batch, &[true]);

            assert!(!batch.result(candidate));
            assert_eq!(
                resources
                    .get_material(handle)
                    .expect("conflicting winner disappeared")
                    .bind_group_id,
                conflicting_bind_group_id
            );
            assert!(batch.private_materials[0].is_some());
        }

        // When the observed owner is still current, publication swaps without
        // growing the slot store and defers destruction of the retired owner.
        let replacement_handle = test_material_handle(4_096);
        let cached = build_gpu_material(&mut resources, &[401]);
        let cached_bind_group_id = cached.bind_group_id;
        resources
            .resources
            .insert_material(replacement_handle, cached);
        let mut replacement_batch = PlannedMaterialCandidateBatch::new();
        let replacement = stage_rebuild(
            &mut resources,
            &mut replacement_batch,
            replacement_handle,
            &[402],
            Some(cached_bind_group_id),
        );
        let replacement_bind_group_id = replacement_batch.private_materials[0]
            .as_ref()
            .expect("private candidate missing")
            .bind_group_id;
        let slot_capacity = resources.resources.material_slot_capacity();

        resources.publish_planned_material_candidates(&mut replacement_batch, &[true]);

        assert!(replacement_batch.result(replacement));
        assert_eq!(resources.resources.material_slot_capacity(), slot_capacity);
        assert_eq!(
            resources
                .get_material(replacement_handle)
                .expect("published Material missing")
                .bind_group_id,
            replacement_bind_group_id
        );
        assert_eq!(
            replacement_batch.private_materials[0]
                .as_ref()
                .expect("retired owner must remain batch-scoped")
                .bind_group_id,
            cached_bind_group_id
        );
        replacement_batch.clear();
        assert!(replacement_batch.is_empty());
    }

    #[test]
    fn publication_gate_fails_closed_under_postflight_and_handle_aba() {
        let mut resources = test_resource_manager();

        // A failed postflight cannot alter the observed cache entry.
        let stale_handle = test_material_handle(3);
        let cached = build_gpu_material(&mut resources, &[301]);
        let cached_bind_group_id = cached.bind_group_id;
        resources.resources.insert_material(stale_handle, cached);
        let mut stale_batch = PlannedMaterialCandidateBatch::new();
        let stale_candidate = stage_rebuild(
            &mut resources,
            &mut stale_batch,
            stale_handle,
            &[302],
            Some(cached_bind_group_id),
        );
        resources.publish_planned_material_candidates(&mut stale_batch, &[false]);
        assert!(!stale_batch.result(stale_candidate));
        let retained = resources
            .get_material(stale_handle)
            .expect("stale publication removed the cache entry");
        assert_eq!(retained.bind_group_id, cached_bind_group_id);
        assert_eq!(retained.resource_ids, resource_ids(&[301]));

        // A logically current but unavailable candidate is still unpublishable.
        let mut unavailable = PlannedMaterialCandidateBatch::new();
        let unavailable_id = unavailable.push_unavailable(
            stale_handle,
            ASSET_VERSION,
            ASSET_IDENTITY,
            MATERIAL_VERSION,
        );
        assert!(!resources.publish_planned_material_candidate(
            &mut unavailable,
            unavailable_id,
            true,
        ));
        assert!(unavailable.all_published());
        assert!(!unavailable.result(unavailable_id));

        // A newer generation retires the obsolete slot before publication.
        let old_handle = test_material_handle_generation(8_192, 1);
        let new_handle = test_material_handle_generation(8_192, 3);
        let old_material = build_gpu_material(&mut resources, &[501]);
        resources
            .resources
            .insert_material(old_handle, old_material);
        let mut new_batch = PlannedMaterialCandidateBatch::new();
        let new_candidate = stage_rebuild(&mut resources, &mut new_batch, new_handle, &[502], None);
        let mut current = [true];
        resources.reserve_planned_material_candidate_slots(&new_batch, &mut current);
        assert_eq!(current, [true]);
        assert!(resources.get_material(old_handle).is_none());
        assert!(resources.get_material(new_handle).is_none());
        let slot_capacity = resources.resources.material_slot_capacity();
        assert!(resources.publish_planned_material_candidate(&mut new_batch, new_candidate, true,));
        assert_eq!(resources.resources.material_slot_capacity(), slot_capacity);
        assert!(resources.get_material(new_handle).is_some());
        assert!(new_batch.private_materials[0].is_none());

        // The inverse ABA direction and null handle both fail closed.
        let obsolete_handle = test_material_handle_generation(12_288, 1);
        let current_handle = test_material_handle_generation(12_288, 3);
        let current_material = build_gpu_material(&mut resources, &[551]);
        let current_bind_group_id = current_material.bind_group_id;
        resources
            .resources
            .insert_material(current_handle, current_material);
        let mut obsolete_batch = PlannedMaterialCandidateBatch::new();
        let obsolete = stage_rebuild(
            &mut resources,
            &mut obsolete_batch,
            obsolete_handle,
            &[552],
            None,
        );
        resources.publish_planned_material_candidates(&mut obsolete_batch, &[true]);
        assert!(!obsolete_batch.result(obsolete));
        assert!(resources.get_material(obsolete_handle).is_none());
        assert_eq!(
            resources
                .get_material(current_handle)
                .expect("newer cache owner was displaced")
                .bind_group_id,
            current_bind_group_id
        );
        assert!(
            !resources
                .resources
                .reserve_material_slot(MaterialHandle::default())
        );

        // Worker-local batches may eventually merge two generations of the
        // same slot index. Reserving the later generation displaces the older
        // empty slot; publication of the older candidate must fail closed and
        // preserve its private owner, while the exact later candidate wins.
        let displaced_handle = test_material_handle_generation(16_384, 1);
        let winning_handle = test_material_handle_generation(16_384, 3);
        let mut merged_batch = PlannedMaterialCandidateBatch::new();
        let displaced = stage_rebuild(
            &mut resources,
            &mut merged_batch,
            displaced_handle,
            &[601],
            None,
        );
        let winner = stage_rebuild(
            &mut resources,
            &mut merged_batch,
            winning_handle,
            &[602],
            None,
        );
        let mut merged_current = [true, true];
        let displaced_owner = merged_batch.private_materials[0]
            .as_deref()
            .expect("displaced private owner missing")
            as *const GpuMaterial;
        let displaced_bind_group_id = merged_batch.private_materials[0]
            .as_ref()
            .expect("displaced private owner missing")
            .bind_group_id;
        resources.reserve_planned_material_candidate_slots(&merged_batch, &mut merged_current);
        assert_eq!(merged_current, [true, true]);

        assert!(!resources.publish_planned_material_candidate(&mut merged_batch, displaced, true,));
        let retained_displaced = merged_batch.private_materials[0]
            .as_deref()
            .expect("failed publication lost its private owner");
        assert_eq!(retained_displaced.bind_group_id, displaced_bind_group_id);
        assert!(std::ptr::eq(retained_displaced, displaced_owner));
        assert!(resources.publish_planned_material_candidate(&mut merged_batch, winner, true,));
        assert!(merged_batch.private_materials[1].is_none());
        assert!(merged_batch.all_published());
        assert!(resources.get_material(displaced_handle).is_none());
        assert_eq!(
            resources
                .get_material(winning_handle)
                .expect("winning generation was not published")
                .resource_ids,
            resource_ids(&[602])
        );

        // Reversing candidate order must reject the obsolete reservation
        // before publication without disturbing the already-reserved winner.
        let reverse_winner_handle = test_material_handle_generation(20_480, 3);
        let reverse_obsolete_handle = test_material_handle_generation(20_480, 1);
        let mut reverse_batch = PlannedMaterialCandidateBatch::new();
        let reverse_winner = stage_rebuild(
            &mut resources,
            &mut reverse_batch,
            reverse_winner_handle,
            &[701],
            None,
        );
        let reverse_obsolete = stage_rebuild(
            &mut resources,
            &mut reverse_batch,
            reverse_obsolete_handle,
            &[702],
            None,
        );
        let mut reverse_current = [true, true];
        resources.reserve_planned_material_candidate_slots(&reverse_batch, &mut reverse_current);
        assert_eq!(reverse_current, [true, false]);

        assert!(resources.publish_planned_material_candidate(
            &mut reverse_batch,
            reverse_winner,
            reverse_current[0],
        ));
        assert!(!resources.publish_planned_material_candidate(
            &mut reverse_batch,
            reverse_obsolete,
            reverse_current[1],
        ));
        assert!(reverse_batch.private_materials[0].is_none());
        assert!(reverse_batch.private_materials[1].is_some());
        assert!(reverse_batch.all_published());
        assert_eq!(
            resources
                .get_material(reverse_winner_handle)
                .expect("reverse-order winner was not published")
                .resource_ids,
            resource_ids(&[701])
        );
        assert!(resources.get_material(reverse_obsolete_handle).is_none());
    }

    #[test]
    fn coherent_recipe_capture_fails_fast_for_writer_and_never_mixes_epochs() {
        let material = Material::new_unlit(glam::Vec4::ONE);
        let version = material.data.version();
        let mut recipe = PlannedMaterialRecipe::new();

        let writer = material.publication_gate().write();
        assert_eq!(
            recipe.capture(&material, version, &[], None, None, None),
            Err(PlannedMaterialRecipeCaptureError::PublicationBusy)
        );
        drop(writer);

        recipe
            .capture(&material, version, &[], None, None, None)
            .expect("stable Material recipe capture failed");
        assert_eq!(
            recipe.pipeline_snapshot().settings().alpha_mode,
            myth_resources::material::AlphaMode::Opaque
        );

        material
            .as_unlit()
            .expect("expected Unlit material")
            .set_alpha_mode(myth_resources::material::AlphaMode::Blend);
        assert_eq!(
            recipe.capture(&material, version, &[], None, None, None),
            Err(PlannedMaterialRecipeCaptureError::EpochDrift)
        );

        let new_version = material.data.version();
        recipe
            .capture(&material, new_version, &[], None, None, None)
            .expect("new Material generation recipe capture failed");
        assert_eq!(
            recipe.pipeline_snapshot().settings().alpha_mode,
            myth_resources::material::AlphaMode::Blend
        );
    }

    #[test]
    fn canonical_cache_keeps_pipeline_but_suppresses_fast_path_for_inexact_uniform() {
        let mut resources = test_resource_manager();
        let handle = test_material_handle(77);
        let material = Material::new_unlit(glam::Vec4::ONE);
        let stamp = material
            .data
            .canonical_binding_stamp()
            .expect("built-in Material must expose a canonical binding stamp");

        let uniform = material.data.uniform_buffer();
        let mut uniform_bytes = Vec::new();
        material.data.with_uniform_bytes(&mut |bytes| {
            uniform_bytes.extend_from_slice(bytes);
        });
        let (uniform_handle, uniform_result) =
            resources.ensure_buffer_ref(&uniform, &uniform_bytes);

        let mut builder = ResourceBuilder::new();
        material.define_bindings(&mut builder);
        resources.prepare_binding_buffers(&builder.bindings);
        let pipeline = Arc::new(MaterialPipelineSnapshot::capture(&material));
        let gpu_material = resources.build_material_from_builder(
            &builder,
            resource_ids(&[uniform_result.resource_id]),
            ASSET_VERSION,
            ASSET_IDENTITY,
            stamp.topology_epoch,
            false,
            Arc::clone(&pipeline),
            Some(stamp),
            None,
        );
        resources.resources.insert_material(handle, gpu_material);

        let (warm_pipeline, warm_stamp) = resources
            .exact_material_recipe_cache(
                handle,
                ASSET_VERSION,
                ASSET_IDENTITY,
                stamp.topology_epoch,
                &[],
            )
            .expect("exact Material cache metadata missing");
        assert!(Arc::ptr_eq(&pipeline, &warm_pipeline));
        assert_eq!(warm_stamp, Some(stamp));

        // Material and buffer TTL are currently independent arenas. Reproduce
        // the structural edge explicitly: retain the persistent Group 1 while
        // its canonical uniform allocation is reclaimed.
        resources
            .resources
            .material_mut(handle)
            .expect("cached Material disappeared")
            .last_used_frame = 1;
        resources.resources.prune(1);
        assert!(resources.resources.buffer(uniform_handle).is_none());

        let (reused_pipeline, fast_stamp) = resources
            .exact_material_recipe_cache(
                handle,
                ASSET_VERSION,
                ASSET_IDENTITY,
                stamp.topology_epoch,
                &[],
            )
            .expect("pipeline metadata should remain reusable");
        assert!(Arc::ptr_eq(&pipeline, &reused_pipeline));
        assert_eq!(fast_stamp, None);

        let mut recipe = PlannedMaterialRecipe::new();
        recipe
            .capture(
                &material,
                stamp.topology_epoch,
                &[],
                Some(reused_pipeline),
                fast_stamp,
                None,
            )
            .expect("inexact warm cache must fall back to an owned recipe");
        assert!(!recipe.canonical_fast_path);
        let mut candidates = PlannedMaterialCandidateBatch::new();
        let candidate = resources.prepare_planned_material_candidate(
            &mut candidates,
            handle,
            ASSET_VERSION,
            ASSET_IDENTITY,
            stamp.topology_epoch,
            (&recipe, recipe.captured_storage()),
            &[],
        );
        resources.publish_planned_material_candidates(&mut candidates, &[true]);
        assert!(candidates.result(candidate));
        let published = resources.get_material(handle).unwrap();
        assert!(resources.material_uniform_is_exact(
            published,
            stamp.uniform,
            published.resource_ids.as_slice()[0],
        ));
        assert!(
            resources
                .resources
                .buffer_by_cpu_id(stamp.uniform.id)
                .is_none()
        );
    }

    #[test]
    fn candidate_batch_storage_retains_reuses_and_trims() {
        let mut batch = PlannedMaterialCandidateBatch::new();
        let handle = test_material_handle(4);
        for version in 0..(PLANNED_MATERIAL_CANDIDATE_BASELINE * 16) {
            batch.push_unavailable(handle, version as u32, version as u64, version as u64);
        }
        let peak_retained = batch.retained_bytes();
        assert!(batch.active_bytes() > 0);
        assert!(peak_retained > PlannedMaterialCandidateBatch::baseline_bytes());

        batch.clear();
        assert!(batch.is_empty());
        assert_eq!(batch.active_bytes(), 0);
        assert_eq!(batch.retained_bytes(), peak_retained);

        batch.trim_capacity(0, peak_retained);
        assert!(batch.retained_bytes() < peak_retained);
        assert!(batch.retained_bytes() >= PlannedMaterialCandidateBatch::baseline_bytes());
        assert_eq!(batch.push_unavailable(handle, 1, 2, 3).index(), 0);
        batch.clear();
        assert!(batch.is_empty());
    }
}
