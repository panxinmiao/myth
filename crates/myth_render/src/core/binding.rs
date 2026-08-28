//! Bind-group cache and the [`Bindings`] trait.
//!
//! The [`myth_resources::BindingResource`] and [`ResourceBuilder`] data types live in
//! `myth_resources`; this module provides the **trait** that connects
//! domain objects (Material, Geometry, Mesh, etc.) to the builder, plus
//! a frame-based bind-group cache with TTL eviction.

use std::hash::{Hash, Hasher};
use std::sync::atomic::{AtomicU64, Ordering};

use rustc_hash::FxHashMap;
use smallvec::SmallVec;

use crate::graph::RenderState;
use crate::graph::capacity::{
    CapacityUsage, estimated_hash_map_footprint, shrink_hash_map_by_family_ratio,
    shrink_vec_by_family_ratio, vec_footprint,
};
use myth_resources::Mesh;
use myth_resources::ResourceBuilder;
use myth_resources::geometry::Geometry;
use myth_resources::material::{Material, RenderableMaterialTrait};
use myth_resources::uniforms::{MorphUniforms, RenderStateUniforms};
use myth_scene::Scene;

/// Binding resource Trait
pub trait Bindings {
    fn define_bindings<'a>(&'a self, builder: &mut ResourceBuilder<'a>);
}

impl Bindings for Material {
    fn define_bindings<'a>(&'a self, builder: &mut ResourceBuilder<'a>) {
        self.data.define_bindings(builder);
    }
}

impl Bindings for Geometry {
    fn define_bindings<'a>(&'a self, builder: &mut ResourceBuilder<'a>) {
        // Morph Target Storage Buffers
        if self.has_morph_targets() {
            // Position morph storage
            if let (Some(buffer), Some(data)) =
                (&self.morph_position_buffer, self.morph_position_bytes())
            {
                builder.add_storage_buffer(
                    "morph_positions",
                    buffer,
                    Some(data),
                    true,
                    wgpu::ShaderStages::VERTEX,
                    Some(myth_resources::WgslStructName::Name("f32".into())),
                );
            }

            // Normal morph storage (optional)
            if let (Some(buffer), Some(data)) =
                (&self.morph_normal_buffer, self.morph_normal_bytes())
            {
                builder.add_storage_buffer(
                    "morph_normals",
                    buffer,
                    Some(data),
                    true,
                    wgpu::ShaderStages::VERTEX,
                    Some(myth_resources::WgslStructName::Name("f32".into())),
                );
            }

            // Tangent morph storage (optional)
            if let (Some(buffer), Some(data)) =
                (&self.morph_tangent_buffer, self.morph_tangent_bytes())
            {
                builder.add_storage_buffer(
                    "morph_tangents",
                    buffer,
                    Some(data),
                    true,
                    wgpu::ShaderStages::VERTEX,
                    Some(myth_resources::WgslStructName::Name("f32".into())),
                );
            }
        }
    }
}

impl Bindings for Mesh {
    fn define_bindings<'a>(&'a self, builder: &mut ResourceBuilder<'a>) {
        // todo: should we check if geometry features contain USE_MORPHING?
        builder.add_uniform::<MorphUniforms>(
            "morph_targets",
            &self.morph_uniforms,
            wgpu::ShaderStages::VERTEX,
        );
    }
}

impl Bindings for RenderState {
    fn define_bindings<'a>(&'a self, builder: &mut ResourceBuilder<'a>) {
        builder.add_uniform::<RenderStateUniforms>(
            "render_state",
            self.uniforms(),
            wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT | wgpu::ShaderStages::COMPUTE,
        );
    }
}

impl Bindings for Scene {
    fn define_bindings<'a>(&'a self, _builder: &mut ResourceBuilder<'a>) {
        // Scene-level Group 0 bindings are defined by the RDG's process-static
        // materialized interface and finalized only from DPE-live resources.
        // This impl remains empty for trait coherence.
    }
}

/// Number of idle frames before a cached bind group is evicted.
const BIND_GROUP_EVICTION_THRESHOLD: u64 = 10;

/// Minimum number of frames between full bind-group cache scans.
///
/// `garbage_collect` is called after every rendered frame, but walking the
/// complete cache at that cadence turns cache history into steady-state CPU
/// work. A stale entry may therefore outlive its idle threshold by less than
/// this interval, while resize and explicit reset paths still use `clear` for
/// immediate release.
const BIND_GROUP_GC_INTERVAL_FRAMES: u64 = 16;

/// Process-unique token source for frame-owned prepared-bind-group stores.
/// Relaxed ordering is sufficient: uniqueness, not synchronization, is the
/// contract.
static NEXT_PREPARED_BIND_GROUP_ATTEMPT: AtomicU64 = AtomicU64::new(1);

fn next_prepared_bind_group_attempt() -> u64 {
    NEXT_PREPARED_BIND_GROUP_ATTEMPT
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |value| {
            value.checked_add(1)
        })
        .expect("prepared bind-group graph-attempt token space exhausted")
}

/// A cached bind group entry with TTL (Time-To-Live) tracking.
///
/// Records the last frame the bind group was accessed so that stale
/// entries can be garbage-collected when the associated physical
/// textures are released by the transient pool.
struct CachedBindGroup {
    bg: wgpu::BindGroup,
    last_accessed_frame: AtomicU64,
}

/// Global bind group cache with frame-based TTL eviction.
///
/// Caches `wgpu::BindGroup` instances keyed by their resource composition.
/// Each entry tracks the last frame it was accessed; entries idle for more
/// than [`BIND_GROUP_EVICTION_THRESHOLD`] consecutive frames are evicted
/// by [`garbage_collect`](Self::garbage_collect), ensuring that VRAM held
/// by stale bind groups (e.g. after SSAO is disabled or a resize occurs)
/// is promptly released.
///
/// RDG nodes never borrow entries from this cache across phases. Live prepare
/// clones each exact handle into its graph attempt's
/// [`PreparedBindGroupStore`], which provides Copy IDs to nodes and owns the
/// handles until execute or abort completes.
pub struct GlobalBindGroupCache {
    cache: FxHashMap<BindGroupKey, CachedBindGroup>,
    current_frame: u64,
    last_gc_frame: u64,
    #[cfg(test)]
    gc_scan_count: u64,
}

impl Default for GlobalBindGroupCache {
    fn default() -> Self {
        Self::new()
    }
}

impl GlobalBindGroupCache {
    #[must_use]
    pub fn new() -> Self {
        Self {
            cache: FxHashMap::default(),
            current_frame: 0,
            last_gc_frame: 0,
            #[cfg(test)]
            gc_scan_count: 0,
        }
    }

    /// Advances the internal frame counter.
    ///
    /// Must be called once per frame **before** any `get` / `insert` /
    /// `get_or_create` calls so that TTL timestamps are correct.
    #[inline]
    pub fn begin_frame(&mut self) {
        self.current_frame += 1;
    }

    /// Returns the current frame number.
    #[inline]
    #[must_use]
    pub fn current_frame(&self) -> u64 {
        self.current_frame
    }

    /// Looks up a cached bind group, updating its TTL timestamp on hit.
    #[must_use]
    pub fn get(&self, key: &BindGroupKey) -> Option<&wgpu::BindGroup> {
        if let Some(entry) = self.cache.get(key) {
            entry
                .last_accessed_frame
                .store(self.current_frame, Ordering::Relaxed);
            Some(&entry.bg)
        } else {
            None
        }
    }

    /// Checks whether the cache contains an entry for the given key
    /// without updating its TTL.
    #[must_use]
    pub fn contains(&self, key: &BindGroupKey) -> bool {
        self.cache.contains_key(key)
    }

    /// Inserts a bind group into the cache with the current frame timestamp.
    pub fn insert(&mut self, key: BindGroupKey, bind_group: wgpu::BindGroup) {
        self.cache.insert(
            key,
            CachedBindGroup {
                bg: bind_group,
                last_accessed_frame: AtomicU64::new(self.current_frame),
            },
        );
    }

    /// Returns an existing entry or creates one via `factory`, updating TTL.
    pub fn get_or_create(
        &mut self,
        key: BindGroupKey,
        factory: impl FnOnce() -> wgpu::BindGroup,
    ) -> &wgpu::BindGroup {
        let frame = self.current_frame;
        let entry = self.cache.entry(key).or_insert_with(|| CachedBindGroup {
            bg: factory(),
            last_accessed_frame: AtomicU64::new(frame),
        });
        entry.last_accessed_frame.store(frame, Ordering::Relaxed);
        &entry.bg
    }

    /// Forcibly clears all entries.
    ///
    /// Call on window resize to drop every bind group that references
    /// now-stale texture views.
    pub fn clear(&mut self) {
        self.cache.clear();
        // A cleared cache has no historical entries to inspect. Start a fresh
        // interval so resources inserted after resize are not scanned again on
        // the immediately following frame.
        self.last_gc_frame = self.current_frame;
    }

    /// Evicts entries that have not been accessed for
    /// [`BIND_GROUP_EVICTION_THRESHOLD`] frames.
    ///
    /// Should be called once at the **end** of each frame, after all passes
    /// have executed. The full cache is scanned at most once every
    /// [`BIND_GROUP_GC_INTERVAL_FRAMES`] frames, so an idle entry can remain
    /// alive for less than one additional scan interval. Explicit
    /// [`clear`](Self::clear) remains immediate.
    pub fn garbage_collect(&mut self) {
        if self.current_frame.saturating_sub(self.last_gc_frame) < BIND_GROUP_GC_INTERVAL_FRAMES {
            return;
        }
        self.last_gc_frame = self.current_frame;
        #[cfg(test)]
        {
            self.gc_scan_count = self.gc_scan_count.saturating_add(1);
        }
        let threshold = self
            .current_frame
            .saturating_sub(BIND_GROUP_EVICTION_THRESHOLD);
        let before = self.cache.len();
        self.cache
            .retain(|_, entry| entry.last_accessed_frame.load(Ordering::Relaxed) >= threshold);
        let evicted = before - self.cache.len();
        if evicted > 0 {
            log::debug!(
                "GlobalBindGroupCache: evicted {evicted} stale entries, {} remaining",
                self.cache.len()
            );
        }
    }

    #[cfg(test)]
    #[must_use]
    fn len(&self) -> usize {
        self.cache.len()
    }

    #[cfg(test)]
    #[must_use]
    const fn gc_scan_count(&self) -> u64 {
        self.gc_scan_count
    }
}

/// Copy handle to a bind group owned by one graph attempt.
///
/// The process-unique 64-bit attempt token prevents a stale ID from aliasing a
/// later frame or a different renderer even when the vector index is reused.
/// Debug builds also distinguish each logical construction of a physically
/// deduplicated bind group, allowing exact SSA provenance checks without
/// cloning another WGPU handle or changing the release lookup path.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PreparedBindGroupId {
    attempt_token: u64,
    index: u32,
    #[cfg(debug_assertions)]
    construction_token: u32,
}

impl PreparedBindGroupId {
    /// Test-only fabrication for the graph's indirect-access validator.
    #[cfg(all(test, debug_assertions))]
    #[inline]
    #[must_use]
    pub(crate) const fn for_test(attempt_token: u64, index: u32, _construction_token: u32) -> Self {
        Self {
            attempt_token,
            index,
            #[cfg(debug_assertions)]
            construction_token: _construction_token,
        }
    }
}

/// Destructor-aware, frame-scoped ownership for bind groups used by live RDG
/// nodes.
///
/// The cross-frame [`GlobalBindGroupCache`] remains the reuse layer, while
/// this store clones the exact WGPU handles needed by the current graph
/// attempt. Pass nodes retain only [`PreparedBindGroupId`] values, so clearing
/// or collecting the persistent cache can never invalidate an in-flight
/// graph. The attempt token turns stale-ID reuse into a checked lookup miss.
pub(crate) struct PreparedBindGroupStore {
    bind_groups: Vec<wgpu::BindGroup>,
    lookup: FxHashMap<BindGroupKey, PreparedBindGroupId>,
    attempt_token: u64,
    #[cfg(debug_assertions)]
    next_construction_token: u32,
}

impl Default for PreparedBindGroupStore {
    fn default() -> Self {
        Self::new()
    }
}

impl PreparedBindGroupStore {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            bind_groups: Vec::new(),
            lookup: FxHashMap::default(),
            attempt_token: next_prepared_bind_group_attempt(),
            #[cfg(debug_assertions)]
            next_construction_token: 0,
        }
    }

    #[must_use]
    pub(crate) fn capacity_usage(&self) -> CapacityUsage {
        vec_footprint(&self.bind_groups, 64) + estimated_hash_map_footprint(&self.lookup, 64)
    }

    pub(crate) fn trim_capacity(&mut self, target_bytes: usize, retained_bytes: usize) {
        shrink_vec_by_family_ratio(&mut self.bind_groups, 64, target_bytes, retained_bytes);
        shrink_hash_map_by_family_ratio(&mut self.lookup, 64, target_bytes, retained_bytes);
    }

    /// Returns a construction ID resolving to the frame-local physical entry
    /// for `key`, cloning a cache-owned WGPU handle only on the first use in
    /// this graph attempt.
    pub(crate) fn get_or_create(
        &mut self,
        cache: &mut GlobalBindGroupCache,
        key: BindGroupKey,
        factory: impl FnOnce() -> wgpu::BindGroup,
    ) -> PreparedBindGroupId {
        if let Some(&id) = self.lookup.get(&key) {
            debug_assert!(self.resolve(id).is_some());
            #[cfg(debug_assertions)]
            return self.fresh_construction_id(id.index);
            #[cfg(not(debug_assertions))]
            return id;
        }

        let bind_group = cache.get_or_create(key.clone(), factory).clone();
        let index = u32::try_from(self.bind_groups.len())
            .expect("one graph attempt cannot prepare more than u32::MAX bind groups");
        #[cfg(debug_assertions)]
        let id = self.fresh_construction_id(index);
        #[cfg(not(debug_assertions))]
        let id = PreparedBindGroupId {
            attempt_token: self.attempt_token,
            index,
        };
        self.bind_groups.push(bind_group);
        let previous = self.lookup.insert(key, id);
        debug_assert!(previous.is_none());
        id
    }

    #[must_use]
    pub(crate) fn resolve(&self, id: PreparedBindGroupId) -> Option<&wgpu::BindGroup> {
        if id.attempt_token != self.attempt_token {
            return None;
        }
        self.bind_groups.get(id.index as usize)
    }

    #[cfg(debug_assertions)]
    #[inline]
    fn fresh_construction_id(&mut self, index: u32) -> PreparedBindGroupId {
        let construction_token = self.next_construction_token;
        self.next_construction_token = self
            .next_construction_token
            .checked_add(1)
            .expect("one graph attempt cannot prepare more than u32::MAX bind-group constructions");
        PreparedBindGroupId {
            attempt_token: self.attempt_token,
            index,
            construction_token,
        }
    }

    pub(crate) fn clear(&mut self) {
        self.lookup.clear();
        self.bind_groups.clear();
        self.attempt_token = next_prepared_bind_group_attempt();
        #[cfg(debug_assertions)]
        {
            self.next_construction_token = 0;
        }
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn len(&self) -> usize {
        self.bind_groups.len()
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn attempt_token(&self) -> u64 {
        self.attempt_token
    }
}

/// Global `BindGroup` cache key.
///
/// Besides the layout and resource identities, the key records the structural
/// recipe of each entry: its binding slot and whether it is a plain resource or
/// a buffer resource. This prevents different descriptor layouts that happen to
/// append the same resource words from aliasing in the cache.
#[derive(Debug, Clone)]
pub struct BindGroupKey {
    layout_id: u64,
    entry_recipe: SmallVec<[u8; 16]>,
    header_fingerprint: u64,
    resources: SmallVec<[u64; 8]>,
}

impl BindGroupKey {
    #[must_use]
    #[inline]
    pub fn new(layout_id: u64) -> Self {
        Self::with_capacities(layout_id, 16, 8)
    }

    /// Creates a key with explicit capacities for a known manual recipe.
    ///
    /// `entry_recipe_bytes` counts encoded entry-header bytes, while
    /// `resource_words` counts flattened `u64` identity words. Capacity never
    /// participates in equality or hashing.
    #[must_use]
    #[inline]
    pub fn with_capacities(
        layout_id: u64,
        entry_recipe_bytes: usize,
        resource_words: usize,
    ) -> Self {
        Self {
            layout_id,
            entry_recipe: SmallVec::with_capacity(entry_recipe_bytes),
            header_fingerprint: layout_id
                .wrapping_add(ENTRY_FINGERPRINT_SEED)
                .wrapping_mul(ENTRY_FINGERPRINT_MIX),
            resources: SmallVec::with_capacity(resource_words),
        }
    }

    /// Appends a non-buffer binding entry to this cache key.
    ///
    /// Call this exactly once for the matching bind-group descriptor entry.
    #[inline]
    pub fn push_resource_entry(&mut self, binding: u32, id: u64) {
        append_entry_recipe(
            &mut self.entry_recipe,
            &mut self.header_fingerprint,
            binding,
            ENTRY_KIND_RESOURCE,
        );
        self.resources.push(id);
    }

    /// Appends a buffer binding entry to this cache key.
    ///
    /// Call this exactly once for the matching bind-group descriptor entry.
    #[inline]
    pub fn push_buffer_entry(&mut self, binding: u32, id: u64, offset: u64, size: Option<u64>) {
        append_entry_recipe(
            &mut self.entry_recipe,
            &mut self.header_fingerprint,
            binding,
            ENTRY_KIND_BUFFER,
        );
        self.resources.push(id);
        self.resources.push(offset);
        self.resources.push(u64::from(size.is_some()));
        self.resources.push(size.unwrap_or(0));
    }

    #[cfg(test)]
    fn with_resource_entry(mut self, binding: u32, id: u64) -> Self {
        self.push_resource_entry(binding, id);
        self
    }

    #[cfg(test)]
    fn with_buffer_entry(mut self, binding: u32, id: u64, offset: u64, size: Option<u64>) -> Self {
        self.push_buffer_entry(binding, id, offset, size);
        self
    }
}

impl PartialEq for BindGroupKey {
    #[inline]
    fn eq(&self, other: &Self) -> bool {
        self.layout_id == other.layout_id
            && self.resources == other.resources
            && self.entry_recipe == other.entry_recipe
    }
}

impl Eq for BindGroupKey {}

impl Hash for BindGroupKey {
    #[inline]
    fn hash<H: Hasher>(&self, state: &mut H) {
        // Equality still compares the complete canonical recipe. Hashing its
        // layout-seeded, incrementally maintained fingerprint keeps the header
        // to one machine word; a fingerprint collision merely reaches `Eq`.
        self.header_fingerprint.hash(state);
        self.resources.hash(state);
    }
}

const ENTRY_KIND_RESOURCE: u64 = 0;
const ENTRY_KIND_BUFFER: u64 = 1;
const ENTRY_FINGERPRINT_SEED: u64 = 0x9e37_79b9_7f4a_7c15;
const ENTRY_FINGERPRINT_MIX: u64 = 0xd6e8_feb8_6659_fd93;

/// Appends one self-delimiting entry descriptor using canonical unsigned
/// LEB128. Concatenated descriptors remain uniquely decodable without a byte
/// per-entry delimiter, and the common binding range occupies one byte.
#[inline]
fn append_entry_recipe(
    recipe: &mut SmallVec<[u8; 16]>,
    fingerprint: &mut u64,
    binding: u32,
    kind: u64,
) {
    let entry_code = (u64::from(binding) << 1) | kind;
    *fingerprint = fingerprint
        .rotate_left(17)
        .wrapping_add(entry_code)
        .wrapping_mul(ENTRY_FINGERPRINT_MIX);
    let mut code = entry_code;
    while code >= 0x80 {
        recipe.push(((code as u8) & 0x7f) | 0x80);
        code >>= 7;
    }
    recipe.push(code as u8);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::settings::{RendererInitConfig, RendererSettings};
    use crate::test_support::SharedTestContext as WgpuContext;

    fn empty_bind_group(device: &wgpu::Device, label: &'static str) -> wgpu::BindGroup {
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some(label),
            entries: &[],
        });
        device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some(label),
            layout: &layout,
            entries: &[],
        })
    }

    #[test]
    fn bind_group_key_distinguishes_swapped_binding_slots() {
        let original = BindGroupKey::new(1)
            .with_resource_entry(0, 11)
            .with_resource_entry(1, 22);
        let swapped = BindGroupKey::new(1)
            .with_resource_entry(1, 11)
            .with_resource_entry(0, 22);

        assert_eq!(original.resources, swapped.resources);
        assert_ne!(original.entry_recipe, swapped.entry_recipe);
        assert_ne!(original, swapped);
    }

    #[test]
    fn bind_group_key_recipe_distinguishes_entry_kind_and_arity() {
        let buffer = BindGroupKey::new(1).with_buffer_entry(3, 17, 64, Some(128));
        let four_resources = BindGroupKey::new(1)
            .with_resource_entry(3, 17)
            .with_resource_entry(3, 64)
            .with_resource_entry(3, 1)
            .with_resource_entry(3, 128);

        assert_eq!(buffer.resources, four_resources.resources);
        assert_eq!(buffer.entry_recipe.as_slice(), &[7]);
        assert_eq!(four_resources.entry_recipe.as_slice(), &[6, 6, 6, 6]);
        assert_ne!(buffer, four_resources);
    }

    #[test]
    fn bind_group_key_recipe_encodes_binding_boundaries_canonically() {
        let key = BindGroupKey::new(1)
            .with_resource_entry(0, 1)
            .with_buffer_entry(0, 2, 0, None)
            .with_resource_entry(63, 3)
            .with_buffer_entry(63, 4, 0, None)
            .with_resource_entry(64, 5)
            .with_buffer_entry(64, 6, 0, None)
            .with_resource_entry(u32::MAX, 11)
            .with_buffer_entry(u32::MAX, 22, 0, None);

        assert_eq!(
            key.entry_recipe.as_slice(),
            &[
                0x00, // (0 << 1) | resource
                0x01, // (0 << 1) | buffer
                0x7e, // (63 << 1) | resource
                0x7f, // (63 << 1) | buffer
                0x80, 0x01, // (64 << 1) | resource
                0x81, 0x01, // (64 << 1) | buffer
                0xfe, 0xff, 0xff, 0xff, 0x1f, // (u32::MAX << 1) | resource
                0xff, 0xff, 0xff, 0xff, 0x1f, // (u32::MAX << 1) | buffer
            ]
        );
    }

    #[test]
    fn bind_group_key_exact_recipe_has_exact_equality_and_hash() {
        let first = BindGroupKey::new(7)
            .with_resource_entry(2, 99)
            .with_buffer_entry(5, 123, 16, Some(256));
        let second = BindGroupKey::with_capacities(7, 64, 64)
            .with_resource_entry(2, 99)
            .with_buffer_entry(5, 123, 16, Some(256));

        assert!(second.entry_recipe.spilled());
        assert!(second.resources.spilled());
        assert_eq!(first, second);
        let mut map = FxHashMap::default();
        map.insert(first, 42);
        assert_eq!(map.get(&second), Some(&42));
    }

    #[test]
    fn bind_group_key_two_buffer_shape_stays_inline() {
        let key = BindGroupKey::new(1)
            .with_buffer_entry(0, 10, 0, Some(256))
            .with_buffer_entry(1, 20, 256, Some(512));

        assert_eq!(key.entry_recipe.as_slice(), &[1, 3]);
        assert_eq!(key.resources.as_slice(), &[10, 0, 1, 256, 20, 256, 1, 512]);
        assert!(!key.entry_recipe.spilled());
        assert!(!key.resources.spilled());
    }

    #[test]
    fn bind_group_key_fifteen_entry_screen_recipe_stays_inline() {
        let key = BindGroupKey::with_capacities(1, 15, 33)
            .with_resource_entry(0, 0x5000)
            .with_resource_entry(1, 0x5001)
            .with_resource_entry(2, 0x5002)
            .with_resource_entry(3, 0x5003)
            .with_resource_entry(4, 0x5004)
            .with_resource_entry(5, 0x5005)
            .with_buffer_entry(6, 0x5006, 0, Some(64))
            .with_buffer_entry(7, 0x5007, 0, None)
            .with_resource_entry(11, 0x500b)
            .with_buffer_entry(12, 0x500c, 0, Some(128))
            .with_resource_entry(13, 0x500d)
            .with_resource_entry(14, 0x500e)
            .with_buffer_entry(8, 0x5008, 0, Some(32))
            .with_buffer_entry(9, 0x5009, 0, None)
            .with_buffer_entry(10, 0x500a, 0, None);

        assert_eq!(
            key.entry_recipe.as_slice(),
            &[0, 2, 4, 6, 8, 10, 13, 15, 22, 25, 26, 28, 17, 19, 21]
        );
        assert_eq!(key.entry_recipe.len(), 15);
        assert!(!key.entry_recipe.spilled());
        assert_eq!(key.resources.len(), 33);
        assert!(key.resources.spilled());
        assert!(key.resources.capacity() >= 33);
    }

    #[test]
    fn frame_store_deduplicates_isolates_attempts_and_survives_cache_clear() {
        let wgpu = pollster::block_on(WgpuContext::new_headless(
            &RendererInitConfig::default(),
            &RendererSettings::default(),
            1,
            1,
            None,
        ))
        .expect("headless GPU context required");

        let mut cache = GlobalBindGroupCache::new();
        cache.begin_frame();
        let mut prepared = PreparedBindGroupStore::new();
        let key = BindGroupKey::new(1)
            .with_resource_entry(0, 7)
            .with_resource_entry(1, 8);
        let id = prepared.get_or_create(&mut cache, key.clone(), || {
            empty_bind_group(&wgpu.device, "Prepared BindGroup A")
        });
        let same = prepared.get_or_create(&mut cache, key.clone(), || {
            panic!("same-frame prepared bind group must be deduplicated")
        });
        #[cfg(debug_assertions)]
        assert_ne!(
            id, same,
            "debug IDs retain exact logical construction provenance"
        );
        #[cfg(not(debug_assertions))]
        assert_eq!(id, same);
        assert_eq!(prepared.len(), 1);
        assert!(std::ptr::eq(
            prepared
                .resolve(id)
                .expect("first construction must resolve"),
            prepared
                .resolve(same)
                .expect("deduplicated construction must resolve"),
        ));

        let swapped_key = BindGroupKey::new(1)
            .with_resource_entry(1, 7)
            .with_resource_entry(0, 8);
        let mut swapped_factory_ran = false;
        let swapped = prepared.get_or_create(&mut cache, swapped_key, || {
            swapped_factory_ran = true;
            empty_bind_group(&wgpu.device, "Prepared BindGroup swapped slots")
        });
        assert!(
            swapped_factory_ran,
            "swapping binding slots must create a distinct physical bind group"
        );
        assert_eq!(prepared.len(), 2);
        assert!(prepared.resolve(swapped).is_some());

        let mut other_attempt = PreparedBindGroupStore::new();
        let other_id = other_attempt.get_or_create(&mut cache, key, || {
            panic!("the cross-frame cache already owns this bind group")
        });
        assert_ne!(id, other_id);
        assert!(other_attempt.resolve(id).is_none());
        assert!(prepared.resolve(other_id).is_none());

        let frame_owned = prepared
            .resolve(id)
            .expect("prepared bind group must resolve")
            .clone();
        cache.clear();
        assert_eq!(prepared.resolve(id), Some(&frame_owned));
        assert!(other_attempt.resolve(other_id).is_some());

        prepared.clear();
        assert!(prepared.resolve(id).is_none());

        let next = prepared.get_or_create(&mut cache, BindGroupKey::new(2), || {
            empty_bind_group(&wgpu.device, "Prepared BindGroup B")
        });
        assert_ne!(id, next);
        assert!(prepared.resolve(id).is_none());
        assert!(prepared.resolve(next).is_some());
    }

    #[test]
    fn global_cache_scans_periodically_and_preserves_recent_entries() {
        let wgpu = pollster::block_on(WgpuContext::new_headless(
            &RendererInitConfig::default(),
            &RendererSettings::default(),
            1,
            1,
            None,
        ))
        .expect("headless GPU context required");

        let mut cache = GlobalBindGroupCache::new();
        cache.begin_frame();
        let idle_key = BindGroupKey::new(10).with_resource_entry(0, 1);
        let active_key = BindGroupKey::new(11).with_resource_entry(0, 2);
        cache.insert(
            idle_key.clone(),
            empty_bind_group(&wgpu.device, "Idle cached BindGroup"),
        );
        cache.insert(
            active_key.clone(),
            empty_bind_group(&wgpu.device, "Active cached BindGroup"),
        );

        // Even though the first entry becomes TTL-eligible before frame 16,
        // calls inside the fixed interval must not walk or mutate the cache.
        for _ in 2..BIND_GROUP_GC_INTERVAL_FRAMES {
            cache.begin_frame();
            assert!(cache.get(&active_key).is_some());
            cache.garbage_collect();
        }
        assert_eq!(cache.current_frame(), BIND_GROUP_GC_INTERVAL_FRAMES - 1);
        assert_eq!(cache.gc_scan_count(), 0);
        assert_eq!(cache.len(), 2);
        assert!(cache.contains(&idle_key));

        // The interval boundary performs one scan: the idle entry is removed,
        // while the entry touched in this frame remains alive.
        cache.begin_frame();
        assert!(cache.get(&active_key).is_some());
        cache.garbage_collect();
        assert_eq!(cache.current_frame(), BIND_GROUP_GC_INTERVAL_FRAMES);
        assert_eq!(cache.gc_scan_count(), 1);
        assert!(!cache.contains(&idle_key));
        assert!(cache.contains(&active_key));

        // Stop touching the surviving entry. It remains until, but not beyond,
        // the next scan boundary.
        for _ in 1..BIND_GROUP_GC_INTERVAL_FRAMES {
            cache.begin_frame();
            cache.garbage_collect();
        }
        assert_eq!(cache.gc_scan_count(), 1);
        assert!(cache.contains(&active_key));
        cache.begin_frame();
        cache.garbage_collect();
        assert_eq!(cache.gc_scan_count(), 2);
        assert!(!cache.contains(&active_key));

        cache.insert(
            BindGroupKey::new(12),
            empty_bind_group(&wgpu.device, "Cleared cached BindGroup"),
        );
        assert_eq!(cache.len(), 1);
        cache.clear();
        assert_eq!(cache.len(), 0, "clear must remain immediate");
    }
}
