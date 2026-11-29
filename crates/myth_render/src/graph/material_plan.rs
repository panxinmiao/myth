//! Graph-attempt ownership and exact snapshots for central draw materials.
//!
//! The store is the CPU-side bridge between draw-intent collection and
//! post-DPE physical preparation. Its destructor-aware asset snapshots own the
//! exact `Arc<Material>` values because the frame arena deliberately skips
//! Drop, while render passes and DrawPlans retain only POD identities and real
//! RDG texture reads.

use std::{num::NonZeroU32, ops::Range, sync::Arc};

use crate::graph::asset_frame::RenderAssetSource;
#[cfg(test)]
use myth_assets::AssetServer;
use myth_assets::{AssetSnapshot, MaterialHandle};
#[cfg(test)]
use myth_assets::{ImageHandle, TextureHandle};
use myth_resources::material::{Material, MaterialType, RenderableMaterialTrait};
use myth_resources::texture::TextureSource;
use rustc_hash::FxHashMap;

#[cfg(test)]
use crate::core::gpu::snapshot_asset_texture_state;
use crate::core::gpu::{
    AssetTextureSnapshot, MaterialPipelineSnapshot, PlannedMaterialCandidateBatch,
    PlannedMaterialCandidateId, PlannedMaterialRecipe, PlannedMaterialTexture,
    SharedStorageMaterialStamp,
};
use crate::core::{BindingInterfaceId, ResourceManager};

use super::asset_frame::GeometryEligibilityResolver;
use super::asset_texture_batch::{AssetTextureBatch, AssetTextureBatchId};
use super::capacity::{
    CapacityUsage, estimated_hash_map_footprint, shrink_hash_map_by_family_ratio,
    shrink_vec_by_family_ratio, vec_footprint,
};
use super::extracted::{ExtractedRenderItem, ExtractedScene};
use super::frame::{DrawPlanKey, FrameSourceId, RenderLists};

mod shared_buffers;

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct MaterialFrameId(NonZeroU32);

impl MaterialFrameId {
    #[inline]
    pub(crate) fn from_index(index: usize) -> Self {
        let raw = u32::try_from(index)
            .ok()
            .and_then(|index| index.checked_add(1))
            .and_then(NonZeroU32::new)
            .expect("material frame record index exceeds u32::MAX - 1");
        Self(raw)
    }

    #[inline]
    const fn index(self) -> usize {
        self.0.get() as usize - 1
    }
}

/// Compact index into the stable-deduplicated material-owner batch captured
/// before texture topology is emitted.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct MaterialAssetSnapshotId(NonZeroU32);

impl MaterialAssetSnapshotId {
    #[inline]
    fn from_index(index: usize) -> Self {
        let raw = u32::try_from(index)
            .ok()
            .and_then(|index| index.checked_add(1))
            .and_then(NonZeroU32::new)
            .expect("material asset snapshot index exceeds u32::MAX - 1");
        Self(raw)
    }

    #[inline]
    const fn index(self) -> usize {
        self.0.get() as usize - 1
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct MaterialPlanKey {
    handle: MaterialHandle,
    asset_version: u32,
    asset_identity: u64,
    material_version: u64,
}

impl MaterialPlanKey {
    fn from_item(item: &ExtractedRenderItem) -> Self {
        Self {
            handle: item.material,
            asset_version: item.material_asset_version,
            asset_identity: item.material_asset_identity,
            material_version: item.material_version,
        }
    }

    fn matches_item(self, item: &ExtractedRenderItem) -> bool {
        self == Self::from_item(item)
    }
}

/// Physical Group 1 interface published only after this material's live
/// post-DPE preparation succeeds. One exact material generation owns one copy.
pub(crate) struct MaterialFrameInterface {
    pub(crate) layout: wgpu::BindGroupLayout,
    pub(crate) layout_id: u64,
    pub(crate) bind_group: wgpu::BindGroup,
    pub(crate) bind_group_id: u64,
    pub(crate) physical_bind_group_id: u64,
    pub(crate) binding_wgsl: Arc<str>,
    pub(crate) binding_interface_id: BindingInterfaceId,
}

#[repr(transparent)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct MaterialFrameInterfaceId(NonZeroU32);

impl MaterialFrameInterfaceId {
    #[inline]
    fn from_index(index: usize) -> Self {
        let raw = u32::try_from(index)
            .ok()
            .and_then(|index| index.checked_add(1))
            .and_then(NonZeroU32::new)
            .expect("material frame interface index exceeds u32::MAX - 1");
        Self(raw)
    }

    #[inline]
    const fn index(self) -> usize {
        self.0.get() as usize - 1
    }
}

struct MaterialFrameRecord {
    live_revision: Option<u64>,
    key: MaterialPlanKey,
    /// Filled only for a DPE-live material. Warm generations borrow their
    /// immutable representative from the exact persistent `GpuMaterial`.
    pipeline: Option<Arc<MaterialPipelineSnapshot>>,
    /// Binding-aligned range shared by the flat TextureSource and canonical
    /// Texture -> Image plan-ID streams. Attachments carry `None`; Asset
    /// bindings retain a plan slot even when their captured state is
    /// unavailable.
    texture_plan_range: Range<usize>,
    attempted: bool,
    /// Success gate for this graph attempt. A persistent `GpuMaterial` with
    /// matching material stamps is insufficient when an Image changed and
    /// this attempt's exact texture materialization failed.
    interface: Option<MaterialFrameInterfaceId>,
}

/// Flat topology recipe returned to Composer before draw consumers are added.
pub(crate) struct DrawMaterialTextureRecipe {
    pub(crate) key: DrawPlanKey,
    texture_range: Range<usize>,
}

/// Destructor-free, capacity-reusing transfer batch for Material topology.
///
/// Variable-length texture dependencies live in one flat arena rather than a
/// `SmallVec` per recipe. This keeps custom materials with more than eight
/// textures on the same warm zero-allocation path as built-in materials and
/// lets Composer return both retained allocations to the graph store.
pub(crate) struct DrawMaterialTextureRecipes {
    recipes: Vec<DrawMaterialTextureRecipe>,
    textures: Vec<PlannedAssetTextureSnapshot>,
}

impl DrawMaterialTextureRecipes {
    #[inline]
    #[cfg(any(test, feature = "rdg_bench_support"))]
    pub(crate) fn len(&self) -> usize {
        self.recipes.len()
    }

    #[inline]
    pub(crate) fn iter(&self) -> impl Iterator<Item = &DrawMaterialTextureRecipe> {
        self.recipes.iter()
    }

    #[inline]
    pub(crate) fn textures(
        &self,
        recipe: &DrawMaterialTextureRecipe,
    ) -> &[PlannedAssetTextureSnapshot] {
        &self.textures[recipe.texture_range.clone()]
    }
}

/// Exact topology snapshot paired with its canonical retained-owner plan.
///
/// Carrying the plan ID through graph construction prevents the post-DPE
/// materializer from rediscovering Texture/Image owners through AssetStorage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PlannedAssetTextureSnapshot {
    pub(crate) owner_plan: AssetTextureBatchId,
    pub(crate) snapshot: AssetTextureSnapshot,
}

/// Destructor-aware material owners and source joins for one graph attempt.
pub(crate) struct MaterialPlanStore {
    #[cfg(feature = "rdg_bench_support")]
    preparation: super::core::RdgMaterialPreparation,
    /// Stable first-occurrence handle order for bounded AssetStorage capture.
    asset_handles: Vec<MaterialHandle>,
    asset_handle_lookup: FxHashMap<MaterialHandle, MaterialAssetSnapshotId>,
    /// Exact visible CPU owners retained through the graph attempt. These are
    /// per-entry observations, not a globally atomic storage transaction.
    asset_snapshots: Vec<AssetSnapshot<MaterialHandle, Material>>,
    asset_current: Vec<bool>,
    plans: Vec<MaterialFrameRecord>,
    /// Flat binding-aligned source stream. This replaces one nested SmallVec
    /// plus one complete AssetTexture snapshot copy per material binding.
    texture_sources: Vec<TextureSource>,
    /// Flat binding-aligned plan IDs for every material record. Keeping this
    /// outside each record avoids one nested allocation for materials with
    /// more than the inline texture count.
    texture_plan_ids: Vec<Option<AssetTextureBatchId>>,
    /// Parallel plan-to-owner and owner-to-plan joins. At most one coherent
    /// material generation can match one captured handle snapshot.
    plan_snapshots: Vec<MaterialAssetSnapshotId>,
    snapshot_plans: Vec<Option<MaterialFrameId>>,
    failed_snapshots: Vec<bool>,
    /// Pregraph source-to-owner qualification. This keeps repeated draws from
    /// re-hashing handles while material records and recipes are published.
    source_snapshots: GenerationStampedSourceJoin<MaterialAssetSnapshotId>,
    /// Dense join indexed exclusively by the intent-visible frame domain.
    /// ExtractedScene may be much larger after view culling.
    source_plans: GenerationStampedSourceJoin<MaterialFrameId>,
    /// Reused stable-deduplicated post-DPE selection and validation scratch.
    selected_snapshot_indices: Vec<usize>,
    selected_current: Vec<bool>,
    live_plans: Vec<MaterialFrameId>,
    selected_texture_lookup: SelectedTexturePlanLookup,
    selected_texture_plan_ids: Vec<AssetTextureBatchId>,
    selected_texture_current: Vec<bool>,
    candidate_textures: Vec<PlannedMaterialTexture>,
    /// One retained attempt-owned CPU recipe reused serially for every live
    /// unique Material. Candidate owners copy only what survives this scratch.
    candidate_recipe: PlannedMaterialRecipe,
    candidates: PlannedMaterialCandidateBatch,
    live_candidates: Vec<Option<PlannedMaterialCandidateId>>,
    candidate_current: Vec<bool>,
    interfaces: Vec<MaterialFrameInterface>,
    recipes: Vec<DrawMaterialTextureRecipe>,
    recipe_textures: Vec<PlannedAssetTextureSnapshot>,
    /// Stable sorted shadow-key scratch. Clearing retains its allocation.
    shadow_keys: Vec<(u64, u32)>,
    /// Generation-mark backing storage retains both length and contents across
    /// graph attempts. The active domains are tracked separately so retained
    /// scratch does not look like live graph state to the capacity ledger.
    recipe_material_marks: Vec<u32>,
    recipe_texture_marks: Vec<u32>,
    recipe_material_active_len: usize,
    recipe_texture_active_len: usize,
    recipe_generation: u32,
    has_live_material: bool,
    captured: bool,
    initialized: bool,
}

const MATERIAL_PLAN_BASELINE: usize = 128;
const MATERIAL_TEXTURE_PLAN_BASELINE: usize = MATERIAL_PLAN_BASELINE * 8;
const MATERIAL_SOURCE_BASELINE: usize = 512;
const MATERIAL_RECIPE_BASELINE: usize = 16;
const MATERIAL_RECIPE_TEXTURE_BASELINE: usize = MATERIAL_RECIPE_BASELINE * 8;
const MATERIAL_TEXTURE_SCRATCH_BASELINE: usize = 16;

/// Generation-stamped dense source join.
///
/// `clear` changes only the active domain. Values and stamps retain their
/// initialized prefix, so a warm attempt neither writes `None` across every
/// frame source nor discards the high-water allocation. Slots are initialized
/// only when an eligible source is actually published.
struct GenerationStampedSourceJoin<T> {
    values: Vec<T>,
    stamps: Vec<u32>,
    generation: u32,
    active_len: usize,
}

impl<T: Copy> GenerationStampedSourceJoin<T> {
    fn with_capacity(capacity: usize) -> Self {
        Self {
            values: Vec::with_capacity(capacity),
            stamps: Vec::with_capacity(capacity),
            generation: 0,
            active_len: 0,
        }
    }

    #[inline]
    fn begin(&mut self, active_len: usize) {
        debug_assert_eq!(self.active_len, 0);
        self.generation = self.generation.wrapping_add(1);
        if self.generation == 0 {
            self.stamps.fill(0);
            self.generation = 1;
        }
        self.active_len = active_len;
    }

    #[inline]
    fn insert(&mut self, index: usize, value: T) {
        assert!(
            index < self.active_len,
            "material source join index exceeds the active frame domain"
        );
        if self.values.len() <= index {
            self.values.resize(index + 1, value);
            self.stamps.resize(index + 1, 0);
        }
        self.values[index] = value;
        self.stamps[index] = self.generation;
    }

    #[inline]
    fn remove(&mut self, index: usize) {
        if index < self.stamps.len() && self.stamps[index] == self.generation {
            self.stamps[index] = 0;
        }
    }

    #[inline]
    fn get(&self, index: usize) -> Option<T> {
        (index < self.active_len && self.stamps.get(index).copied() == Some(self.generation))
            .then(|| self.values[index])
    }

    #[inline]
    fn clear(&mut self) {
        self.active_len = 0;
    }

    #[inline]
    fn is_empty(&self) -> bool {
        self.active_len == 0
    }

    fn capacity_usage(&self, baseline: usize) -> CapacityUsage {
        let active_len = self.active_len.min(self.values.len());
        CapacityUsage::new(
            active_len.saturating_mul(std::mem::size_of::<T>() + std::mem::size_of::<u32>()),
            self.values
                .capacity()
                .saturating_mul(std::mem::size_of::<T>())
                .saturating_add(
                    self.stamps
                        .capacity()
                        .saturating_mul(std::mem::size_of::<u32>()),
                ),
            baseline.saturating_mul(std::mem::size_of::<T>() + std::mem::size_of::<u32>()),
        )
    }

    fn trim_capacity(&mut self, baseline: usize, target_bytes: usize, retained_bytes: usize) {
        debug_assert_eq!(self.active_len, 0);
        self.values.clear();
        self.stamps.clear();
        shrink_vec_by_family_ratio(&mut self.values, baseline, target_bytes, retained_bytes);
        shrink_vec_by_family_ratio(&mut self.stamps, baseline, target_bytes, retained_bytes);
        self.generation = 0;
    }
}

/// Retained sparse AssetTextureBatchId -> selected slot join.
///
/// Capacity follows the DPE-live selected domain rather than the complete
/// graph-build Texture domain. `clear` retains buckets for warm reuse; the
/// family-level hysteretic trimmer owns historical high-water reclamation.
#[derive(Default)]
struct SelectedTexturePlanLookup {
    slots: FxHashMap<AssetTextureBatchId, u32>,
}

impl SelectedTexturePlanLookup {
    #[inline]
    fn begin(&mut self) {
        self.slots.clear();
    }

    #[inline]
    fn get_or_insert(&mut self, id: AssetTextureBatchId, vacant_slot: usize) -> (usize, bool) {
        match self.slots.entry(id) {
            std::collections::hash_map::Entry::Occupied(entry) => (*entry.get() as usize, false),
            std::collections::hash_map::Entry::Vacant(entry) => {
                let slot = u32::try_from(vacant_slot)
                    .expect("selected Asset Texture slot exceeds u32::MAX");
                entry.insert(slot);
                (vacant_slot, true)
            }
        }
    }

    #[inline]
    fn slot(&self, id: AssetTextureBatchId) -> Option<usize> {
        self.slots.get(&id).map(|&slot| slot as usize)
    }

    #[inline]
    fn clear(&mut self) {
        self.slots.clear();
    }

    fn capacity_usage(&self) -> CapacityUsage {
        estimated_hash_map_footprint(&self.slots, MATERIAL_PLAN_BASELINE)
    }

    fn trim_capacity(&mut self, target_bytes: usize, retained_bytes: usize) {
        shrink_hash_map_by_family_ratio(
            &mut self.slots,
            MATERIAL_PLAN_BASELINE,
            target_bytes,
            retained_bytes,
        );
    }
}

// All captured plans of a world share one sealed selection for the whole graph attempt.
fn with_current_materials(
    has_live_material: bool,
    assets: RenderAssetSource<'_>,
    snapshots: &[AssetSnapshot<MaterialHandle, Material>],
    indices: &[usize],
    current: &mut Vec<bool>,
    mut publish: impl FnMut(usize, &[usize], &[bool]),
) {
    if has_live_material {
        assets
            .materials()
            .revalidate_selected_batched_at_publish(snapshots, indices, current, publish);
    } else {
        current.clear();
        current.resize(indices.len(), true);
        publish(0, indices, current);
    }
}

impl MaterialPlanStore {
    #[must_use]
    pub(crate) fn new() -> Self {
        Self {
            #[cfg(feature = "rdg_bench_support")]
            preparation: super::core::RdgMaterialPreparation::default(),
            asset_handles: Vec::with_capacity(MATERIAL_PLAN_BASELINE),
            asset_handle_lookup: FxHashMap::default(),
            asset_snapshots: Vec::with_capacity(MATERIAL_PLAN_BASELINE),
            asset_current: Vec::with_capacity(MATERIAL_PLAN_BASELINE),
            plans: Vec::with_capacity(MATERIAL_PLAN_BASELINE),
            texture_sources: Vec::with_capacity(MATERIAL_TEXTURE_PLAN_BASELINE),
            texture_plan_ids: Vec::with_capacity(MATERIAL_TEXTURE_PLAN_BASELINE),
            plan_snapshots: Vec::with_capacity(MATERIAL_PLAN_BASELINE),
            snapshot_plans: Vec::with_capacity(MATERIAL_PLAN_BASELINE),
            failed_snapshots: Vec::with_capacity(MATERIAL_PLAN_BASELINE),
            source_snapshots: GenerationStampedSourceJoin::with_capacity(MATERIAL_SOURCE_BASELINE),
            source_plans: GenerationStampedSourceJoin::with_capacity(MATERIAL_SOURCE_BASELINE),
            selected_snapshot_indices: Vec::with_capacity(MATERIAL_PLAN_BASELINE),
            selected_current: Vec::with_capacity(MATERIAL_PLAN_BASELINE),
            live_plans: Vec::with_capacity(MATERIAL_PLAN_BASELINE),
            selected_texture_lookup: SelectedTexturePlanLookup::default(),
            selected_texture_plan_ids: Vec::with_capacity(MATERIAL_PLAN_BASELINE),
            selected_texture_current: Vec::with_capacity(MATERIAL_PLAN_BASELINE),
            candidate_textures: Vec::with_capacity(MATERIAL_TEXTURE_SCRATCH_BASELINE),
            candidate_recipe: PlannedMaterialRecipe::new(),
            candidates: PlannedMaterialCandidateBatch::new(),
            live_candidates: Vec::with_capacity(MATERIAL_PLAN_BASELINE),
            candidate_current: Vec::with_capacity(MATERIAL_PLAN_BASELINE),
            interfaces: Vec::with_capacity(MATERIAL_PLAN_BASELINE),
            recipes: Vec::with_capacity(MATERIAL_RECIPE_BASELINE),
            recipe_textures: Vec::with_capacity(MATERIAL_RECIPE_TEXTURE_BASELINE),
            shadow_keys: Vec::with_capacity(MATERIAL_RECIPE_BASELINE),
            recipe_material_marks: Vec::with_capacity(MATERIAL_PLAN_BASELINE),
            recipe_texture_marks: Vec::with_capacity(MATERIAL_TEXTURE_PLAN_BASELINE),
            recipe_material_active_len: 0,
            recipe_texture_active_len: 0,
            recipe_generation: 0,
            has_live_material: false,
            captured: false,
            initialized: false,
        }
    }

    /// Capture exact material owners and register their Asset Texture requests
    /// for the CPU-visible draw-intent union. This performs no GPU interaction.
    pub(crate) fn capture<'src>(
        &mut self,
        assets: impl Into<RenderAssetSource<'src>>,
        extracted_scene: &ExtractedScene,
        render_lists: &RenderLists,
        geometry_eligibility: GeometryEligibilityResolver<'_>,
        asset_textures: &mut AssetTextureBatch,
    ) {
        let assets = assets.into();
        assert!(
            !self.captured && !self.initialized,
            "material plans may be captured only once per graph attempt"
        );
        debug_assert!(self.asset_handles.is_empty());
        debug_assert!(self.asset_handle_lookup.is_empty());
        debug_assert!(self.asset_snapshots.is_empty());
        debug_assert!(self.asset_current.is_empty());
        debug_assert!(self.plans.is_empty());
        debug_assert!(self.texture_sources.is_empty());
        debug_assert!(self.texture_plan_ids.is_empty());
        debug_assert!(self.plan_snapshots.is_empty());
        debug_assert!(self.snapshot_plans.is_empty());
        debug_assert!(self.failed_snapshots.is_empty());
        debug_assert!(self.source_snapshots.is_empty());
        debug_assert!(self.source_plans.is_empty());
        debug_assert!(self.selected_snapshot_indices.is_empty());
        debug_assert!(self.selected_current.is_empty());
        debug_assert!(self.live_plans.is_empty());
        debug_assert!(self.selected_texture_plan_ids.is_empty());
        debug_assert!(self.selected_texture_current.is_empty());
        debug_assert!(self.selected_texture_lookup.slots.is_empty());
        debug_assert!(self.candidate_textures.is_empty());
        debug_assert_eq!(self.candidate_recipe.active_bytes(), 0);
        debug_assert!(self.candidates.is_empty());
        debug_assert!(self.live_candidates.is_empty());
        debug_assert!(self.candidate_current.is_empty());
        debug_assert!(self.interfaces.is_empty());
        debug_assert!(self.recipes.is_empty());
        debug_assert!(self.recipe_textures.is_empty());
        debug_assert!(self.shadow_keys.is_empty());
        debug_assert_eq!(self.recipe_material_active_len, 0);
        debug_assert_eq!(self.recipe_texture_active_len, 0);

        self.source_snapshots
            .begin(render_lists.frame_source_count());
        self.source_plans.begin(render_lists.frame_source_count());

        // Stable-deduplicate only Geometry-qualified material handles before
        // any AssetStorage owner is cloned or any material/texture state is
        // derived. Repeated draws therefore contribute only dense source IDs.
        for source in render_lists.frame_source_ids() {
            let Some(extracted_source) = render_lists.extracted_source(source) else {
                continue;
            };
            let Some(item) = extracted_scene.render_item(extracted_source.index()) else {
                continue;
            };
            // This check must precede handle deduplication and later plan
            // reuse: stale Geometry must not introduce Material topology.
            if !geometry_eligibility.source_is_eligible(source, item) {
                continue;
            }
            let snapshot_id = match self.asset_handle_lookup.entry(item.material) {
                std::collections::hash_map::Entry::Occupied(entry) => *entry.get(),
                std::collections::hash_map::Entry::Vacant(entry) => {
                    let id = MaterialAssetSnapshotId::from_index(self.asset_handles.len());
                    self.asset_handles.push(item.material);
                    entry.insert(id);
                    id
                }
            };
            self.source_snapshots.insert(source.index(), snapshot_id);
        }

        assets
            .materials()
            .snapshot_batched(&self.asset_handles, &mut self.asset_snapshots);
        debug_assert_eq!(self.asset_handles.len(), self.asset_snapshots.len());
        self.snapshot_plans.resize(self.asset_snapshots.len(), None);
        self.failed_snapshots
            .resize(self.asset_snapshots.len(), false);

        // Derive each exact visible owner at most once. Source stamps that do
        // not match the retained allocation are removed before they can reuse
        // a record derived for another source.
        for source in render_lists.frame_source_ids() {
            let Some(snapshot_id) = self.source_snapshots.get(source.index()) else {
                continue;
            };
            let Some(extracted_source) = render_lists.extracted_source(source) else {
                self.source_snapshots.remove(source.index());
                continue;
            };
            let Some(item) = extracted_scene.render_item(extracted_source.index()) else {
                self.source_snapshots.remove(source.index());
                continue;
            };
            if !self.snapshot_matches_item(assets, snapshot_id, item) {
                self.source_snapshots.remove(source.index());
                continue;
            }
            if self.snapshot_plans[snapshot_id.index()].is_none()
                && !self.failed_snapshots[snapshot_id.index()]
                && self
                    .capture_snapshot_plan(assets, asset_textures, snapshot_id, item, extracted_scene)
                    .is_err()
            {
                self.failed_snapshots[snapshot_id.index()] = true;
            }
        }

        self.captured = true;
    }

    /// Resolve all Material texture recipes from the one canonical
    /// Texture -> Image batch, then publish source joins and topology.
    ///
    /// Material and Skybox contribute requests before the batch is sealed, so
    /// this phase never reopens either AssetStorage per binding.
    pub(crate) fn finalize_texture_snapshots<'src>(
        &mut self,
        assets: impl Into<RenderAssetSource<'src>>,
        extracted_scene: &ExtractedScene,
        render_lists: &RenderLists,
        asset_textures: &AssetTextureBatch,
    ) {
        let assets = assets.into();
        assert!(self.captured, "material owners were not captured");
        assert!(
            !self.initialized,
            "material texture snapshots may be finalized only once"
        );

        // Texture topology is checked once per unique plan, followed by one
        // bounded selected AssetStorage batch. The owner validation comes
        // last so a replacement during texture inspection cannot publish a
        // stale material recipe.
        debug_assert_eq!(self.plans.len(), self.selected_snapshot_indices.len());
        self.selected_current.clear();
        for index in 0..self.plans.len() {
            let id = MaterialFrameId::from_index(index);
            let record = &self.plans[index];
            let texture_sources = &self.texture_sources[record.texture_plan_range.clone()];
            let texture_plan_ids = &self.texture_plan_ids[record.texture_plan_range.clone()];
            let current = record.live_revision.is_none()
                || self.material_owner(id).is_some_and(|material| {
                    material_record_content_matches_batch(
                        material,
                        record,
                        texture_sources,
                        texture_plan_ids,
                        asset_textures,
                    )
                });
            self.selected_current.push(current);
        }
        with_current_materials(
            self.has_live_material,
            assets,
            &self.asset_snapshots,
            &self.selected_snapshot_indices,
            &mut self.asset_current,
            |_, _, _| {},
        );
        debug_assert_eq!(self.plans.len(), self.asset_current.len());
        for index in 0..self.plans.len() {
            self.selected_current[index] =
                self.selected_current[index] && self.asset_current[index];
        }

        for source in render_lists.frame_source_ids() {
            let Some(snapshot_id) = self.source_snapshots.get(source.index()) else {
                continue;
            };
            let Some(id) = self.snapshot_plans[snapshot_id.index()] else {
                continue;
            };
            let Some(extracted_source) = render_lists.extracted_source(source) else {
                continue;
            };
            let Some(item) = extracted_scene.render_item(extracted_source.index()) else {
                continue;
            };
            if self.selected_current.get(id.index()).copied() == Some(true)
                && self.plans[id.index()].key.matches_item(item)
            {
                self.source_plans.insert(source.index(), id);
            }
        }

        self.push_recipe(
            DrawPlanKey::Opaque,
            render_lists
                .opaque
                .iter()
                .map(|intent| intent.source)
                .chain(render_lists.gpu_opaque_representatives()),
            asset_textures,
        );
        if !render_lists.outline_occlusion.is_empty() {
            self.push_recipe(
                DrawPlanKey::OutlineOcclusion,
                render_lists
                    .outline_occlusion
                    .iter()
                    .map(|intent| intent.source),
                asset_textures,
            );
        }
        if !render_lists.outline.is_empty() {
            self.push_recipe(
                DrawPlanKey::OutlineMask,
                render_lists.outline.iter().map(|intent| intent.source),
                asset_textures,
            );
        }
        self.push_recipe(
            DrawPlanKey::Transparent,
            render_lists.transparent.iter().map(|intent| intent.source),
            asset_textures,
        );
        self.shadow_keys
            .extend(render_lists.shadow_queues.keys().copied());
        self.shadow_keys.sort_unstable();
        for shadow_index in 0..self.shadow_keys.len() {
            let (light_id, layer_index) = self.shadow_keys[shadow_index];
            self.push_recipe(
                DrawPlanKey::Shadow {
                    light_id,
                    layer_index,
                },
                render_lists.shadow_queues[&(light_id, layer_index)]
                    .iter()
                    .map(|intent| intent.source),
                asset_textures,
            );
        }

        self.initialized = true;
    }

    fn capture_snapshot_plan(
        &mut self,
        assets: RenderAssetSource<'_>,
        asset_textures: &mut AssetTextureBatch,
        snapshot_id: MaterialAssetSnapshotId,
        item: &ExtractedRenderItem,
        extracted_scene: &ExtractedScene,
    ) -> Result<(), crate::core::gpu::PlannedMaterialRecipeCaptureError> {
        let Some(loaded) = self.asset_snapshots[snapshot_id.index()].loaded() else {
            return Err(crate::core::gpu::PlannedMaterialRecipeCaptureError::EpochDrift);
        };
        let material = loaded.asset();
        let key = MaterialPlanKey::from_item(item);
        let texture_plan_start = self.texture_sources.len();
        let live_revision = if let Some((recipe, _)) = assets.recipe(item.material) {
            self.texture_sources
                .extend_from_slice(recipe.topology_sources());
            None
        } else {
            let Some(publication) = material.try_read_publication() else {
                return Err(crate::core::gpu::PlannedMaterialRecipeCaptureError::PublicationBusy);
            };
            if material.data.version() != key.material_version
                || extracted_scene
                    .material_publication_revision(item.material)
                    .is_some_and(|revision| revision != publication.revision())
            {
                return Err(crate::core::gpu::PlannedMaterialRecipeCaptureError::EpochDrift);
            }
            material
                .data
                .visit_textures(&mut |source| self.texture_sources.push(*source));
            if material.data.version() != key.material_version {
                self.texture_sources.truncate(texture_plan_start);
                return Err(crate::core::gpu::PlannedMaterialRecipeCaptureError::EpochDrift);
            }
            Some(publication.revision())
        };

        debug_assert_eq!(self.texture_plan_ids.len(), texture_plan_start);
        for &source in &self.texture_sources[texture_plan_start..] {
            let asset_plan = match source {
                TextureSource::Asset(handle) => Some(asset_textures.request(handle)),
                TextureSource::Attachment(_, _) => None,
            };
            self.texture_plan_ids.push(asset_plan);
        }
        let texture_plan_range = texture_plan_start..self.texture_plan_ids.len();
        self.has_live_material |= live_revision.is_some();
        let record = MaterialFrameRecord {
            live_revision,
            key,
            pipeline: None,
            texture_plan_range,
            attempted: false,
            interface: None,
        };

        let id = MaterialFrameId::from_index(self.plans.len());
        self.plans.push(record);
        self.plan_snapshots.push(snapshot_id);
        self.selected_snapshot_indices.push(snapshot_id.index());
        assert!(
            self.snapshot_plans[snapshot_id.index()]
                .replace(id)
                .is_none()
        );
        Ok(())
    }

    #[inline]
    fn snapshot_matches_item(
        &self,
        assets: RenderAssetSource<'_>,
        id: MaterialAssetSnapshotId,
        item: &ExtractedRenderItem,
    ) -> bool {
        self.asset_snapshots
            .get(id.index())
            .is_some_and(|snapshot| {
                snapshot.handle() == item.material
                    && snapshot.loaded().is_some_and(|loaded| {
                        (loaded.version(), loaded.identity())
                            == (item.material_asset_version, item.material_asset_identity)
                            && (assets.materials().is_selected(item.material)
                                || loaded.asset().data.version() == item.material_version)
                    })
            })
    }

    #[inline]
    fn material_owner(&self, id: MaterialFrameId) -> Option<&Arc<Material>> {
        let snapshot_id = *self.plan_snapshots.get(id.index())?;
        self.asset_snapshots
            .get(snapshot_id.index())?
            .loaded()
            .map(myth_assets::LoadedAssetSnapshot::asset)
    }

    fn push_recipe(
        &mut self,
        key: DrawPlanKey,
        sources: impl IntoIterator<Item = FrameSourceId>,
        asset_textures: &AssetTextureBatch,
    ) {
        self.recipe_generation = self.recipe_generation.wrapping_add(1);
        if self.recipe_generation == 0 {
            self.recipe_material_marks.fill(0);
            self.recipe_texture_marks.fill(0);
            self.recipe_generation = 1;
        }
        let generation = self.recipe_generation;
        if self.recipe_material_marks.len() < self.plans.len() {
            self.recipe_material_marks.resize(self.plans.len(), 0);
        }
        self.recipe_material_active_len = self.plans.len();
        let texture_start = self.recipe_textures.len();
        for source in sources {
            let Some(plan) = self.source_plans.get(source.index()) else {
                continue;
            };
            if self.recipe_material_marks[plan.index()] == generation {
                continue;
            }
            self.recipe_material_marks[plan.index()] = generation;
            let record = &self.plans[plan.index()];
            let texture_sources = &self.texture_sources[record.texture_plan_range.clone()];
            let texture_plan_ids = &self.texture_plan_ids[record.texture_plan_range.clone()];
            debug_assert_eq!(texture_sources.len(), texture_plan_ids.len());
            for (&source, &owner_plan) in texture_sources.iter().zip(texture_plan_ids) {
                let Some(owner_plan) = owner_plan else {
                    continue;
                };
                debug_assert!(matches!(source, TextureSource::Asset(_)));
                let Some(snapshot) = asset_textures
                    .state(owner_plan)
                    .and_then(|state| state.ready)
                else {
                    continue;
                };
                if self.recipe_texture_marks.len() <= owner_plan.index() {
                    self.recipe_texture_marks.resize(owner_plan.index() + 1, 0);
                }
                self.recipe_texture_active_len =
                    self.recipe_texture_active_len.max(owner_plan.index() + 1);
                if self.recipe_texture_marks[owner_plan.index()] != generation {
                    self.recipe_texture_marks[owner_plan.index()] = generation;
                    self.recipe_textures.push(PlannedAssetTextureSnapshot {
                        owner_plan,
                        snapshot,
                    });
                }
            }
        }
        self.recipes.push(DrawMaterialTextureRecipe {
            key,
            texture_range: texture_start..self.recipe_textures.len(),
        });
    }

    /// Move the topology recipes out once all material producers are about to
    /// be registered. Plans and source joins remain owned through post-DPE
    /// preparation; only this temporary Vec changes ownership.
    pub(crate) fn take_topology_recipes(&mut self) -> DrawMaterialTextureRecipes {
        assert!(self.initialized, "material plans were not captured");
        DrawMaterialTextureRecipes {
            recipes: std::mem::take(&mut self.recipes),
            textures: std::mem::take(&mut self.recipe_textures),
        }
    }

    /// Return both temporary flat allocations after Composer has wired their
    /// logical dependencies.
    pub(crate) fn recycle_topology_recipes(&mut self, mut batch: DrawMaterialTextureRecipes) {
        assert!(
            self.recipes.is_empty() && self.recipe_textures.is_empty(),
            "topology recipe storage is already active"
        );
        batch.recipes.clear();
        batch.textures.clear();
        self.recipes = batch.recipes;
        self.recipe_textures = batch.textures;
    }

    /// Prepare each unique material referenced by the DPE-live source union.
    /// Only a fully revalidated successful attempt opens the source join.
    pub(crate) fn prepare_live<'src>(
        &mut self,
        assets: impl Into<RenderAssetSource<'src>>,
        asset_textures: &mut AssetTextureBatch,
        resource_manager: &mut ResourceManager,
        live_sources: &[FrameSourceId],
    ) {
        let assets = assets.into();
        self.prepare_live_impl(
            assets,
            asset_textures,
            resource_manager,
            live_sources,
            |_| {},
            |_| {},
        );
    }

    fn prepare_live_impl<'src>(
        &mut self,
        assets: impl Into<RenderAssetSource<'src>>,
        asset_textures: &mut AssetTextureBatch,
        resource_manager: &mut ResourceManager,
        live_sources: &[FrameSourceId],
        after_candidates: impl FnOnce(&ResourceManager),
        after_reservations: impl FnOnce(&ResourceManager),
    ) {
        let assets = assets.into();
        assert!(self.initialized, "material plans were not captured");
        #[cfg(feature = "rdg_bench_support")]
        {
            self.preparation = super::core::RdgMaterialPreparation {
                captured_sources: self.source_snapshots.active_len as u64,
                captured_materials: self.asset_handles.len() as u64,
                captured_plans: self.plans.len() as u64,
                captured_texture_sources: self.texture_sources.len() as u64,
                live_sources: live_sources.len() as u64,
                ..Default::default()
            };
        }
        #[cfg(feature = "rdg_bench_support")]
        let uniform_uploads_before = resource_manager.benchmark_material_uniform_upload_totals();

        #[cfg(feature = "rdg_bench_support")]
        let selection_started = web_time::Instant::now();
        self.selected_snapshot_indices.clear();
        self.selected_current.clear();
        self.live_plans.clear();
        self.selected_texture_plan_ids.clear();
        self.selected_texture_current.clear();
        self.live_candidates.clear();
        self.candidate_current.clear();
        debug_assert_eq!(self.candidate_recipe.active_bytes(), 0);
        debug_assert!(self.candidates.is_empty());
        self.selected_texture_lookup.begin();
        for &source in live_sources {
            let Some(id) = self.source_plans.get(source.index()) else {
                continue;
            };
            if self.plans[id.index()].attempted {
                continue;
            }
            self.plans[id.index()].attempted = true;
            self.live_plans.push(id);
            self.selected_snapshot_indices
                .push(self.plan_snapshots[id.index()].index());
            self.live_candidates.push(None);

            let record = &self.plans[id.index()];
            for &texture in &self.texture_plan_ids[record.texture_plan_range.clone()] {
                let Some(texture) = texture else {
                    continue;
                };
                let (_, inserted) = self
                    .selected_texture_lookup
                    .get_or_insert(texture, self.selected_texture_plan_ids.len());
                if inserted {
                    self.selected_texture_plan_ids.push(texture);
                }
            }
        }

        // Material owners are checked before candidate construction. Ready
        // Asset Textures were already accepted by their canonical lazy import;
        // their exact physical tokens are consumed below. One final complete
        // T -> I -> T barrier after candidate work remains the publication
        // linearization point for both ready and unavailable dependencies.
        #[cfg(feature = "rdg_bench_support")]
        {
            self.preparation.live_materials = self.live_plans.len() as u64;
            self.preparation.live_textures = self.selected_texture_plan_ids.len() as u64;
        }
        #[cfg(feature = "rdg_bench_support")]
        {
            self.preparation.stage_elapsed_ns[0] = selection_started
                .elapsed()
                .as_nanos()
                .min(u128::from(u64::MAX))
                as u64;
        }
        #[cfg(feature = "rdg_bench_support")]
        let material_preflight_started = web_time::Instant::now();
        with_current_materials(
            self.has_live_material,
            assets,
            &self.asset_snapshots,
            &self.selected_snapshot_indices,
            &mut self.selected_current,
            |_, _, _| {},
        );
        debug_assert_eq!(self.live_plans.len(), self.selected_current.len());
        #[cfg(feature = "rdg_bench_support")]
        {
            self.preparation.stage_elapsed_ns[1] = material_preflight_started
                .elapsed()
                .as_nanos()
                .min(u128::from(u64::MAX))
                as u64;
        }

        // Immutable shared snapshots are retained through publication. Later
        // conflicts close every affected source, including earlier candidates.
        #[cfg(feature = "rdg_bench_support")]
        let recipe_candidate_started = web_time::Instant::now();
        let mut shared_buffers = shared_buffers::SharedBufferBatch::default();

        for live_index in 0..self.live_plans.len() {
            if !self.selected_current[live_index] {
                continue;
            }
            let id = self.live_plans[live_index];
            let snapshot_id = self.plan_snapshots[id.index()];
            let Some(material) = self.asset_snapshots[snapshot_id.index()]
                .loaded()
                .map(myth_assets::LoadedAssetSnapshot::asset)
            else {
                self.selected_current[live_index] = false;
                continue;
            };
            let record = &self.plans[id.index()];
            let texture_sources = &self.texture_sources[record.texture_plan_range.clone()];
            let texture_plan_ids = &self.texture_plan_ids[record.texture_plan_range.clone()];
            // This sealed source/plan join is immutable attempt data. The
            // recipe capture below checks the mutable Material epoch and full
            // topology in one coherent read before any GPU candidate exists.
            if texture_sources.len() != texture_plan_ids.len()
                || !texture_sources
                    .iter()
                    .zip(texture_plan_ids)
                    .all(|(&source, &batch_id)| {
                        material_texture_source_matches_batch(source, batch_id, asset_textures)
                    })
            {
                self.selected_current[live_index] = false;
                continue;
            }
            let key = record.key;
            let texture_plan_range = record.texture_plan_range.clone();

            self.candidate_textures.clear();
            for (&source, &texture) in self.texture_sources[texture_plan_range.clone()]
                .iter()
                .zip(&self.texture_plan_ids[texture_plan_range])
            {
                self.candidate_textures.push(PlannedMaterialTexture {
                    source,
                    asset: texture.and_then(|texture| asset_textures.state(texture)),
                    physical: texture.and_then(|texture| asset_textures.physical_binding(texture)),
                });
            }
            // Keep lookup -> capture -> conflict check -> candidate inside one
            // exclusive manager call. The callback cannot borrow that manager.
            let retained_recipe = assets.recipe(key.handle);
            let captured = if let Some(recipe) = retained_recipe {
                Ok(Some(resource_manager.prepare_planned_material_candidate(
                    &mut self.candidates,
                    key.handle,
                    key.asset_version,
                    key.asset_identity,
                    key.material_version,
                    recipe,
                    &self.candidate_textures,
                )))
            } else {
                resource_manager.capture_and_prepare_planned_material_candidate(
                    &mut self.candidates,
                    key.handle,
                    key.asset_version,
                    key.asset_identity,
                    key.material_version,
                    material,
                    texture_sources,
                    &mut self.candidate_recipe,
                    &self.candidate_textures,
                    |recipe| {
                        for snapshot in recipe.shared_buffers() {
                            shared_buffers.observe(snapshot, live_index);
                        }
                        !shared_buffers.rejects(live_index)
                    },
                )
            };
            let candidate = match captured {
                Ok(candidate) => candidate,
                Err(_) => {
                    #[cfg(feature = "rdg_bench_support")]
                    {
                        self.preparation.recipe_failed += 1;
                        self.preparation.resource_builder_capture_calls +=
                            self.candidate_recipe.benchmark_builder_capture_calls();
                    }
                    self.selected_current[live_index] = false;
                    continue;
                }
            };
            #[cfg(feature = "rdg_bench_support")]
            {
                self.preparation.resource_builder_capture_calls +=
                    self.candidate_recipe.benchmark_builder_capture_calls();
                match retained_recipe
                    .map_or(&self.candidate_recipe, |(recipe, _)| recipe)
                    .benchmark_recipe_kind()
                {
                    0 => self.preparation.recipe_canonical += 1,
                    1 => self.preparation.recipe_shared += 1,
                    _ => self.preparation.recipe_generic += 1,
                }
            }
            let Some(candidate) = candidate else {
                self.selected_current[live_index] = false;
                self.candidate_recipe.clear();
                continue;
            };
            #[cfg(feature = "rdg_bench_support")]
            match self.candidates.benchmark_candidate_kind(candidate) {
                0 => self.preparation.candidate_existing += 1,
                1 => self.preparation.candidate_rebuild += 1,
                _ => self.preparation.candidate_unavailable += 1,
            }
            // Rebuild candidates clone this Arc into their unpublished owner;
            // warm candidates do not. Move the recipe's sole remaining owner
            // into the frame plan without another atomic increment/decrement.
            self.plans[id.index()].pipeline = Some(match retained_recipe {
                Some((recipe, _)) => Arc::clone(recipe.pipeline_snapshot()),
                None => self.candidate_recipe.take_pipeline_snapshot(),
            });
            self.candidate_recipe.clear();
            debug_assert_eq!(candidate.index(), self.candidate_current.len());
            self.candidate_current.push(false);
            self.live_candidates[live_index] = Some(candidate);
        }

        #[cfg(feature = "rdg_bench_support")]
        {
            self.preparation.stage_elapsed_ns[2] = recipe_candidate_started
                .elapsed()
                .as_nanos()
                .min(u128::from(u64::MAX))
                as u64;
        }

        after_candidates(resource_manager);

        // GPU buffer/layout/BG work may overlap a Texture state or owner-local
        // Material mutation. Repeat the complete-state Texture barrier and all
        // potentially locking Material recipe checks before opening the final
        // bounded AssetStorage publication gate.
        #[cfg(feature = "rdg_bench_support")]
        let texture_postflight_started = web_time::Instant::now();
        self.selected_texture_current.clear();
        self.selected_texture_current.extend_from_slice(
            asset_textures.postflight_states_selected(assets, &self.selected_texture_plan_ids),
        );
        #[cfg(feature = "rdg_bench_support")]
        {
            self.preparation.stage_elapsed_ns[3] = texture_postflight_started
                .elapsed()
                .as_nanos()
                .min(u128::from(u64::MAX))
                as u64;
        }
        #[cfg(feature = "rdg_bench_support")]
        let content_postflight_started = web_time::Instant::now();
        for live_index in 0..self.live_plans.len() {
            if self.live_candidates[live_index].is_none() || shared_buffers.rejects(live_index) {
                self.selected_current[live_index] = false;
                continue;
            }
            let id = self.live_plans[live_index];
            let record = &self.plans[id.index()];
            let texture_sources = &self.texture_sources[record.texture_plan_range.clone()];
            let texture_plan_ids = &self.texture_plan_ids[record.texture_plan_range.clone()];
            let textures_current = texture_plan_ids.iter().flatten().all(|texture| {
                self.selected_texture_lookup
                    .slot(*texture)
                    .and_then(|slot| self.selected_texture_current.get(slot))
                    .copied()
                    == Some(true)
            });
            let content_current = record.live_revision.is_none()
                || self.material_owner(id).is_some_and(|material| {
                    material_record_content_matches_batch(
                        material,
                        record,
                        texture_sources,
                        texture_plan_ids,
                        asset_textures,
                    )
                });
            self.selected_current[live_index] =
                self.selected_current[live_index] && textures_current && content_current;
        }

        #[cfg(feature = "rdg_bench_support")]
        {
            self.preparation.stage_elapsed_ns[4] = content_postflight_started
                .elapsed()
                .as_nanos()
                .min(u128::from(u64::MAX))
                as u64;
        }

        // Interface growth and WGPU owner clones must happen outside the
        // Material storage guard. The callback below is intentionally bounded
        // to exact asset checks and cache CAS.
        if !self.candidates.is_empty() {
            #[cfg(feature = "rdg_bench_support")]
            let reservations_started = web_time::Instant::now();
            for (live_index, candidate) in self.live_candidates.iter().copied().enumerate() {
                if let Some(candidate) = candidate {
                    self.candidate_current[candidate.index()] = self.selected_current[live_index];
                }
            }
            resource_manager.reserve_planned_material_candidate_slots(
                &self.candidates,
                &mut self.candidate_current,
            );
            #[cfg(feature = "rdg_bench_support")]
            {
                self.preparation.stage_elapsed_ns[5] = reservations_started
                    .elapsed()
                    .as_nanos()
                    .min(u128::from(u64::MAX))
                    as u64;
            }

            after_reservations(resource_manager);
            #[cfg(feature = "rdg_bench_support")]
            let publish_gate_started = web_time::Instant::now();

            let asset_snapshots = &self.asset_snapshots;
            let selected_snapshot_indices = &self.selected_snapshot_indices;
            let plan_snapshots = &self.plan_snapshots;
            let live_plans = &self.live_plans;
            let live_candidates = &self.live_candidates;
            let candidate_current = &mut self.candidate_current;
            let candidates = &mut self.candidates;
            let plans = &self.plans;

            with_current_materials(
                self.has_live_material,
                assets,
                asset_snapshots,
                selected_snapshot_indices,
                &mut self.asset_current,
                |start, snapshot_indices, material_current| {
                    let end = start + material_current.len();
                    debug_assert_eq!(snapshot_indices, &selected_snapshot_indices[start..end]);
                    for (chunk_index, &asset_is_current) in material_current.iter().enumerate() {
                        let live_index = start + chunk_index;
                        let Some(candidate) = live_candidates[live_index] else {
                            continue;
                        };
                        let id = live_plans[live_index];
                        let snapshot_id = plan_snapshots[id.index()];
                        let final_epoch_is_current = plans[id.index()].live_revision.is_none()
                            || asset_snapshots[snapshot_id.index()].loaded().is_some_and(
                                |loaded| {
                                    material_publication_is_current(
                                        loaded.asset(),
                                        plans[id.index()].key.material_version,
                                        plans[id.index()].live_revision,
                                        candidates.canonical_binding_stamp(candidate),
                                        candidates.shared_storage_stamp(candidate),
                                    )
                                },
                            );
                        let current = candidate_current[candidate.index()]
                            && asset_is_current
                            && final_epoch_is_current;
                        candidate_current[candidate.index()] = resource_manager
                            .publish_planned_material_candidate(candidates, candidate, current);
                    }
                },
            );
            debug_assert!(self.candidates.all_published());
            #[cfg(feature = "rdg_bench_support")]
            {
                self.preparation.stage_elapsed_ns[6] = publish_gate_started
                    .elapsed()
                    .as_nanos()
                    .min(u128::from(u64::MAX))
                    as u64;
            }
        }

        #[cfg(feature = "rdg_bench_support")]
        let interfaces_started = web_time::Instant::now();
        self.interfaces.reserve(
            self.candidate_current
                .iter()
                .filter(|&&accepted| accepted)
                .count(),
        );

        // The persistent cache cannot be mutated by another renderer thread.
        // Once the bounded gate accepts an exact candidate, frame-local WGPU
        // owners may therefore be cloned without extending AssetStorage lock
        // hold time. A later asset replacement does not invalidate this
        // retained graph-attempt snapshot.
        for (live_index, candidate) in self.live_candidates.iter().copied().enumerate() {
            let Some(candidate) = candidate else {
                continue;
            };
            if !self.candidate_current[candidate.index()] {
                #[cfg(feature = "rdg_bench_support")]
                {
                    self.preparation.candidate_rejected += 1;
                }
                continue;
            }
            let id = self.live_plans[live_index];
            let key = self.plans[id.index()].key;
            let Some(gpu_material) = resource_manager.get_material(key.handle) else {
                continue;
            };
            if (gpu_material.asset_version, gpu_material.asset_identity)
                != (key.asset_version, key.asset_identity)
                || gpu_material.version != key.material_version
            {
                continue;
            }
            let interface = MaterialFrameInterface {
                layout: gpu_material.layout.clone(),
                layout_id: gpu_material.layout_id,
                bind_group: gpu_material.bind_group.clone(),
                bind_group_id: gpu_material.sort_bind_group_id,
                physical_bind_group_id: gpu_material.physical_bind_group_id(),
                binding_wgsl: gpu_material.binding_wgsl.clone(),
                binding_interface_id: gpu_material.binding_interface_id,
            };
            let interface_id = MaterialFrameInterfaceId::from_index(self.interfaces.len());
            self.interfaces.push(interface);
            self.plans[id.index()].interface = Some(interface_id);
        }

        #[cfg(feature = "rdg_bench_support")]
        {
            self.preparation.stage_elapsed_ns[7] = interfaces_started
                .elapsed()
                .as_nanos()
                .min(u128::from(u64::MAX))
                as u64;
        }

        #[cfg(feature = "rdg_bench_support")]
        {
            let after = resource_manager.benchmark_material_uniform_upload_totals();
            self.preparation.published_interfaces = self.interfaces.len() as u64;
            self.preparation.uniform_page_uploads =
                after.0.saturating_sub(uniform_uploads_before.0);
            self.preparation.uniform_page_upload_bytes =
                after.1.saturating_sub(uniform_uploads_before.1);
        }
        self.candidate_textures.clear();
        self.candidate_recipe.clear();
        self.candidate_current.clear();
        self.live_candidates.clear();
        self.selected_texture_current.clear();
        self.selected_texture_plan_ids.clear();
        self.selected_texture_lookup.clear();
        self.candidates.clear();
    }

    #[cfg(test)]
    pub(crate) fn prepare_live_with_hook(
        &mut self,
        assets: &AssetServer,
        asset_textures: &mut AssetTextureBatch,
        resource_manager: &mut ResourceManager,
        live_sources: &[FrameSourceId],
        after_candidates: impl FnOnce(&ResourceManager),
    ) {
        self.prepare_live_impl(
            assets,
            asset_textures,
            resource_manager,
            live_sources,
            after_candidates,
            |_| {},
        );
    }

    #[cfg(test)]
    pub(crate) fn prepare_live_with_publication_hook(
        &mut self,
        assets: &AssetServer,
        asset_textures: &mut AssetTextureBatch,
        resource_manager: &mut ResourceManager,
        live_sources: &[FrameSourceId],
        after_reservations: impl FnOnce(&ResourceManager),
    ) {
        self.prepare_live_impl(
            assets,
            asset_textures,
            resource_manager,
            live_sources,
            |_| {},
            after_reservations,
        );
    }

    #[must_use]
    pub(crate) const fn resolver(&self) -> MaterialPlanResolver<'_> {
        MaterialPlanResolver { store: self }
    }

    #[cfg(feature = "rdg_bench_support")]
    pub(crate) const fn preparation_snapshot(&self) -> super::core::RdgMaterialPreparation {
        self.preparation
    }

    pub(crate) fn clear(&mut self) {
        self.recipes.clear();
        self.recipe_textures.clear();
        self.shadow_keys.clear();
        // Keep generation-mark lengths and contents. Clearing these vectors
        // would make the next warm attempt write O(materials + textures)
        // zeroes before the generation stamps can do their job.
        self.recipe_material_active_len = 0;
        self.recipe_texture_active_len = 0;
        self.interfaces.clear();
        self.candidates.clear();
        self.candidate_current.clear();
        self.live_candidates.clear();
        self.candidate_recipe.clear();
        self.candidate_textures.clear();
        self.selected_texture_current.clear();
        self.selected_texture_plan_ids.clear();
        self.selected_texture_lookup.clear();
        self.live_plans.clear();
        self.selected_current.clear();
        self.selected_snapshot_indices.clear();
        self.source_plans.clear();
        self.source_snapshots.clear();
        self.failed_snapshots.clear();
        self.snapshot_plans.clear();
        self.plan_snapshots.clear();
        self.texture_plan_ids.clear();
        self.texture_sources.clear();
        self.plans.clear();
        self.asset_current.clear();
        self.asset_snapshots.clear();
        self.asset_handle_lookup.clear();
        self.asset_handles.clear();
        self.has_live_material = false;
        self.captured = false;
        self.initialized = false;
    }

    pub(crate) fn capacity_usage(&self) -> CapacityUsage {
        vec_footprint(&self.asset_handles, MATERIAL_PLAN_BASELINE)
            + estimated_hash_map_footprint(&self.asset_handle_lookup, MATERIAL_PLAN_BASELINE)
            + vec_footprint(&self.asset_snapshots, MATERIAL_PLAN_BASELINE)
            + vec_footprint(&self.asset_current, MATERIAL_PLAN_BASELINE)
            + vec_footprint(&self.plans, MATERIAL_PLAN_BASELINE)
            + vec_footprint(&self.texture_sources, MATERIAL_TEXTURE_PLAN_BASELINE)
            + vec_footprint(&self.texture_plan_ids, MATERIAL_TEXTURE_PLAN_BASELINE)
            + vec_footprint(&self.plan_snapshots, MATERIAL_PLAN_BASELINE)
            + vec_footprint(&self.snapshot_plans, MATERIAL_PLAN_BASELINE)
            + vec_footprint(&self.failed_snapshots, MATERIAL_PLAN_BASELINE)
            + self
                .source_snapshots
                .capacity_usage(MATERIAL_SOURCE_BASELINE)
            + self.source_plans.capacity_usage(MATERIAL_SOURCE_BASELINE)
            + vec_footprint(&self.selected_snapshot_indices, MATERIAL_PLAN_BASELINE)
            + vec_footprint(&self.selected_current, MATERIAL_PLAN_BASELINE)
            + vec_footprint(&self.live_plans, MATERIAL_PLAN_BASELINE)
            + self.selected_texture_lookup.capacity_usage()
            + vec_footprint(&self.selected_texture_plan_ids, MATERIAL_PLAN_BASELINE)
            + vec_footprint(&self.selected_texture_current, MATERIAL_PLAN_BASELINE)
            + vec_footprint(&self.candidate_textures, MATERIAL_TEXTURE_SCRATCH_BASELINE)
            + CapacityUsage::new(
                self.candidate_recipe.active_bytes(),
                self.candidate_recipe.retained_bytes(),
                PlannedMaterialRecipe::baseline_bytes(),
            )
            + CapacityUsage::new(
                self.candidates.active_bytes(),
                self.candidates.retained_bytes(),
                PlannedMaterialCandidateBatch::baseline_bytes(),
            )
            + vec_footprint(&self.live_candidates, MATERIAL_PLAN_BASELINE)
            + vec_footprint(&self.candidate_current, MATERIAL_PLAN_BASELINE)
            + vec_footprint(&self.interfaces, MATERIAL_PLAN_BASELINE)
            + vec_footprint(&self.recipes, MATERIAL_RECIPE_BASELINE)
            + vec_footprint(&self.recipe_textures, MATERIAL_RECIPE_TEXTURE_BASELINE)
            + vec_footprint(&self.shadow_keys, MATERIAL_RECIPE_BASELINE)
            + CapacityUsage::new(
                self.recipe_material_active_len
                    .saturating_mul(std::mem::size_of::<u32>()),
                self.recipe_material_marks
                    .capacity()
                    .saturating_mul(std::mem::size_of::<u32>()),
                MATERIAL_PLAN_BASELINE.saturating_mul(std::mem::size_of::<u32>()),
            )
            + CapacityUsage::new(
                self.recipe_texture_active_len
                    .saturating_mul(std::mem::size_of::<u32>()),
                self.recipe_texture_marks
                    .capacity()
                    .saturating_mul(std::mem::size_of::<u32>()),
                MATERIAL_TEXTURE_PLAN_BASELINE.saturating_mul(std::mem::size_of::<u32>()),
            )
    }

    pub(crate) fn trim_capacity(&mut self, target_bytes: usize, retained_bytes: usize) {
        assert!(
            !self.captured && !self.initialized,
            "live material-plan scratch cannot be trimmed"
        );
        debug_assert_eq!(self.recipe_material_active_len, 0);
        debug_assert_eq!(self.recipe_texture_active_len, 0);
        shrink_vec_by_family_ratio(
            &mut self.asset_handles,
            MATERIAL_PLAN_BASELINE,
            target_bytes,
            retained_bytes,
        );
        shrink_hash_map_by_family_ratio(
            &mut self.asset_handle_lookup,
            MATERIAL_PLAN_BASELINE,
            target_bytes,
            retained_bytes,
        );
        shrink_vec_by_family_ratio(
            &mut self.asset_snapshots,
            MATERIAL_PLAN_BASELINE,
            target_bytes,
            retained_bytes,
        );
        shrink_vec_by_family_ratio(
            &mut self.asset_current,
            MATERIAL_PLAN_BASELINE,
            target_bytes,
            retained_bytes,
        );
        shrink_vec_by_family_ratio(
            &mut self.plans,
            MATERIAL_PLAN_BASELINE,
            target_bytes,
            retained_bytes,
        );
        shrink_vec_by_family_ratio(
            &mut self.texture_sources,
            MATERIAL_TEXTURE_PLAN_BASELINE,
            target_bytes,
            retained_bytes,
        );
        shrink_vec_by_family_ratio(
            &mut self.texture_plan_ids,
            MATERIAL_TEXTURE_PLAN_BASELINE,
            target_bytes,
            retained_bytes,
        );
        shrink_vec_by_family_ratio(
            &mut self.plan_snapshots,
            MATERIAL_PLAN_BASELINE,
            target_bytes,
            retained_bytes,
        );
        shrink_vec_by_family_ratio(
            &mut self.snapshot_plans,
            MATERIAL_PLAN_BASELINE,
            target_bytes,
            retained_bytes,
        );
        shrink_vec_by_family_ratio(
            &mut self.failed_snapshots,
            MATERIAL_PLAN_BASELINE,
            target_bytes,
            retained_bytes,
        );
        self.source_snapshots
            .trim_capacity(MATERIAL_SOURCE_BASELINE, target_bytes, retained_bytes);
        self.source_plans
            .trim_capacity(MATERIAL_SOURCE_BASELINE, target_bytes, retained_bytes);
        shrink_vec_by_family_ratio(
            &mut self.selected_snapshot_indices,
            MATERIAL_PLAN_BASELINE,
            target_bytes,
            retained_bytes,
        );
        shrink_vec_by_family_ratio(
            &mut self.selected_current,
            MATERIAL_PLAN_BASELINE,
            target_bytes,
            retained_bytes,
        );
        shrink_vec_by_family_ratio(
            &mut self.live_plans,
            MATERIAL_PLAN_BASELINE,
            target_bytes,
            retained_bytes,
        );
        self.selected_texture_lookup
            .trim_capacity(target_bytes, retained_bytes);
        shrink_vec_by_family_ratio(
            &mut self.selected_texture_plan_ids,
            MATERIAL_PLAN_BASELINE,
            target_bytes,
            retained_bytes,
        );
        shrink_vec_by_family_ratio(
            &mut self.selected_texture_current,
            MATERIAL_PLAN_BASELINE,
            target_bytes,
            retained_bytes,
        );
        shrink_vec_by_family_ratio(
            &mut self.candidate_textures,
            MATERIAL_TEXTURE_SCRATCH_BASELINE,
            target_bytes,
            retained_bytes,
        );
        self.candidate_recipe.trim_capacity();
        self.candidates.trim_capacity(target_bytes, retained_bytes);
        shrink_vec_by_family_ratio(
            &mut self.live_candidates,
            MATERIAL_PLAN_BASELINE,
            target_bytes,
            retained_bytes,
        );
        shrink_vec_by_family_ratio(
            &mut self.candidate_current,
            MATERIAL_PLAN_BASELINE,
            target_bytes,
            retained_bytes,
        );
        shrink_vec_by_family_ratio(
            &mut self.interfaces,
            MATERIAL_PLAN_BASELINE,
            target_bytes,
            retained_bytes,
        );
        shrink_vec_by_family_ratio(
            &mut self.recipes,
            MATERIAL_RECIPE_BASELINE,
            target_bytes,
            retained_bytes,
        );
        shrink_vec_by_family_ratio(
            &mut self.recipe_textures,
            MATERIAL_RECIPE_TEXTURE_BASELINE,
            target_bytes,
            retained_bytes,
        );
        shrink_vec_by_family_ratio(
            &mut self.shadow_keys,
            MATERIAL_RECIPE_BASELINE,
            target_bytes,
            retained_bytes,
        );
        // Trimming is an explicit cold-path reclamation point. Dropping the
        // retained mark domains here lets their allocations shrink; the next
        // recipe generation safely initializes only the regrown suffix.
        self.recipe_material_marks.clear();
        self.recipe_texture_marks.clear();
        self.recipe_material_active_len = 0;
        self.recipe_texture_active_len = 0;
        shrink_vec_by_family_ratio(
            &mut self.recipe_material_marks,
            MATERIAL_PLAN_BASELINE,
            target_bytes,
            retained_bytes,
        );
        shrink_vec_by_family_ratio(
            &mut self.recipe_texture_marks,
            MATERIAL_TEXTURE_PLAN_BASELINE,
            target_bytes,
            retained_bytes,
        );
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.asset_handles.is_empty()
            && self.asset_handle_lookup.is_empty()
            && self.asset_snapshots.is_empty()
            && self.asset_current.is_empty()
            && self.plans.is_empty()
            && self.texture_sources.is_empty()
            && self.texture_plan_ids.is_empty()
            && self.plan_snapshots.is_empty()
            && self.snapshot_plans.is_empty()
            && self.failed_snapshots.is_empty()
            && self.source_snapshots.is_empty()
            && self.source_plans.is_empty()
            && self.selected_snapshot_indices.is_empty()
            && self.selected_current.is_empty()
            && self.live_plans.is_empty()
            && self.selected_texture_plan_ids.is_empty()
            && self.selected_texture_current.is_empty()
            && self.selected_texture_lookup.slots.is_empty()
            && self.candidate_textures.is_empty()
            && self.candidate_recipe.active_bytes() == 0
            && self.candidates.is_empty()
            && self.live_candidates.is_empty()
            && self.candidate_current.is_empty()
            && self.interfaces.is_empty()
            && self.recipes.is_empty()
            && self.recipe_textures.is_empty()
            && self.shadow_keys.is_empty()
            && self.recipe_material_active_len == 0
            && self.recipe_texture_active_len == 0
            && !self.captured
            && !self.initialized
    }
}

impl Default for MaterialPlanStore {
    fn default() -> Self {
        Self::new()
    }
}

/// Immutable exact source join consumed by central draw preparation.
#[derive(Clone, Copy)]
pub(crate) struct MaterialPlanResolver<'a> {
    store: &'a MaterialPlanStore,
}

impl<'a> MaterialPlanResolver<'a> {
    #[must_use]
    pub(crate) fn prepared_material(
        self,
        source: FrameSourceId,
        item: &ExtractedRenderItem,
    ) -> Option<PreparedMaterialFrame<'a>> {
        let id = self.store.source_plans.get(source.index())?;
        let plan = self.store.plans.get(id.index())?;
        let material = plan
            .live_revision
            .and_then(|_| self.store.material_owner(id).map(Arc::as_ref));
        let interface = self.store.interfaces.get(plan.interface?.index())?;
        plan.key
            .matches_item(item)
            .then_some(PreparedMaterialFrame {
                id,
                record: plan,
                material,
                interface,
            })
    }

    #[must_use]
    pub(crate) fn material(self, id: MaterialFrameId) -> Option<PreparedMaterialFrame<'a>> {
        let record = self.store.plans.get(id.index())?;
        let material = record
            .live_revision
            .and_then(|_| self.store.material_owner(id).map(Arc::as_ref));
        let interface = self.store.interfaces.get(record.interface?.index())?;
        Some(PreparedMaterialFrame {
            id,
            record,
            material,
            interface,
        })
    }
}

#[derive(Clone, Copy)]
pub(crate) struct PreparedMaterialFrame<'a> {
    id: MaterialFrameId,
    record: &'a MaterialFrameRecord,
    material: Option<&'a Material>,
    interface: &'a MaterialFrameInterface,
}

impl<'a> PreparedMaterialFrame<'a> {
    #[inline]
    pub(crate) const fn id(self) -> MaterialFrameId {
        self.id
    }

    #[inline]
    pub(crate) fn pipeline(self) -> &'a MaterialPipelineSnapshot {
        self.record
            .pipeline
            .as_deref()
            .expect("prepared Material lost its DPE-live pipeline snapshot")
    }

    #[inline]
    pub(crate) const fn interface(self) -> &'a MaterialFrameInterface {
        self.interface
    }

    #[inline]
    pub(crate) const fn handle(self) -> MaterialHandle {
        self.record.key.handle
    }

    #[inline]
    pub(crate) const fn asset_version(self) -> u32 {
        self.record.key.asset_version
    }

    #[inline]
    pub(crate) const fn asset_identity(self) -> u64 {
        self.record.key.asset_identity
    }

    #[inline]
    pub(crate) const fn material_version(self) -> u64 {
        self.record.key.material_version
    }

    #[inline]
    pub(crate) fn pipeline_state_is_current(self) -> bool {
        self.material.is_none_or(|material| {
            material.data.version() == self.record.key.material_version
                && material.publication_gate().idle_revision() == self.record.live_revision
        })
    }
}

#[cfg(test)]
fn material_plan_is_current(
    assets: &AssetServer,
    expected: &Arc<Material>,
    record: &MaterialFrameRecord,
    textures: &[PlannedMaterialTexture],
) -> bool {
    let Some((material, asset_version, asset_identity)) =
        assets.materials.get_entry_with_identity(record.key.handle)
    else {
        return false;
    };
    if (asset_version, asset_identity) != (record.key.asset_version, record.key.asset_identity)
        || !Arc::ptr_eq(&material, expected)
        || expected.data.version() != record.key.material_version
    {
        return false;
    }

    material_record_content_is_current(assets, expected, record, textures)
        && assets
            .materials
            .get_entry_with_identity(record.key.handle)
            .is_some_and(|(current, version, identity)| {
                version == record.key.asset_version
                    && identity == record.key.asset_identity
                    && Arc::ptr_eq(&current, expected)
            })
}

/// Final non-blocking owner-local publication gate. This helper returns before
/// the cache-side CAS runs, so neither a Material read guard nor mutable asset
/// component lock can extend cache mutation/destructor work.
fn material_publication_is_current(
    material: &Material,
    expected_version: u64,
    expected_revision: Option<u64>,
    expected_canonical_stamp: Option<myth_resources::material::CanonicalMaterialBindingStamp>,
    expected_shared_stamp: Option<&SharedStorageMaterialStamp>,
) -> bool {
    let Some(publication) = material.try_read_publication() else {
        return false;
    };
    expected_revision.is_none_or(|revision| revision == publication.revision())
        && material.data.version() == expected_version
        && expected_canonical_stamp
            .is_none_or(|expected| material.data.canonical_binding_stamp() == Some(expected))
        && expected_shared_stamp.is_none_or(|expected| {
            material
                .data
                .shared_storage_binding_snapshot()
                .is_some_and(|snapshot| expected.matches(&snapshot))
        })
}

/// Validate one immutable source/plan join without reopening AssetStorage.
#[inline]
fn material_texture_source_matches_batch(
    source: TextureSource,
    batch_id: Option<AssetTextureBatchId>,
    asset_textures: &AssetTextureBatch,
) -> bool {
    match (source, batch_id) {
        (TextureSource::Asset(handle), Some(batch_id)) => asset_textures
            .state(batch_id)
            .is_some_and(|state| state.texture_handle == handle),
        (TextureSource::Attachment(_, _), None) => true,
        _ => false,
    }
}

/// Validate the owner-local Material epoch and binding order against the
/// already sealed cross-storage batch. This is the graph-publication path: it
/// performs no per-binding AssetStorage query.
fn material_record_content_matches_batch(
    material: &Material,
    record: &MaterialFrameRecord,
    texture_sources: &[TextureSource],
    texture_plan_ids: &[Option<AssetTextureBatchId>],
    asset_textures: &AssetTextureBatch,
) -> bool {
    let Some(publication) = material.try_read_publication() else {
        return false;
    };
    if record
        .live_revision
        .is_some_and(|revision| revision != publication.revision())
        || material.data.version() != record.key.material_version
        || texture_sources.len() != texture_plan_ids.len()
    {
        return false;
    }

    // Built-in materials make their texture topology part of the atomic
    // Material epoch. Re-walking the locked texture table at every transaction
    // barrier is therefore redundant; the captured source/plan stream remains
    // canonical while that epoch is unchanged. Hand-written Custom materials
    // retain the structural fallback below.
    if !matches!(material.data, MaterialType::Custom(_)) {
        return texture_sources
            .iter()
            .zip(texture_plan_ids)
            .all(|(&source, &batch_id)| {
                material_texture_source_matches_batch(source, batch_id, asset_textures)
            })
            && material.data.version() == record.key.material_version;
    }

    let mut texture_index = 0usize;
    let mut matches = true;
    material.data.visit_textures(&mut |source| {
        if !matches {
            return;
        }
        let Some(&planned_source) = texture_sources.get(texture_index) else {
            matches = false;
            return;
        };
        let Some(&batch_id) = texture_plan_ids.get(texture_index) else {
            matches = false;
            return;
        };
        texture_index += 1;
        if planned_source != *source {
            matches = false;
            return;
        }
        matches = material_texture_source_matches_batch(*source, batch_id, asset_textures);
    });

    matches
        && texture_index == texture_sources.len()
        && material.data.version() == record.key.material_version
}

/// Validate owner-local Material epochs and the complete texture-source
/// recipe without acquiring the Material AssetStorage lock. Production paths
/// pair this with one bounded batch revalidation of exact retained owners.
#[cfg(test)]
fn material_record_content_is_current(
    assets: &AssetServer,
    material: &Material,
    record: &MaterialFrameRecord,
    textures: &[PlannedMaterialTexture],
) -> bool {
    let Some(_publication) = material.try_read_publication() else {
        return false;
    };
    if material.data.version() != record.key.material_version {
        return false;
    }

    let mut texture_index = 0usize;
    let mut matches = true;
    material.data.visit_textures(&mut |source| {
        if !matches {
            return;
        }
        let Some(planned) = textures.get(texture_index) else {
            matches = false;
            return;
        };
        texture_index += 1;
        if planned.source != *source {
            matches = false;
            return;
        }
        match *source {
            TextureSource::Asset(handle) => {
                matches = planned.asset.is_some_and(|state| {
                    state.texture_handle == handle
                        && snapshot_asset_texture_state(assets, handle) == state
                });
            }
            TextureSource::Attachment(_, _) => matches = planned.asset.is_none(),
        }
    });

    matches
        && texture_index == textures.len()
        && material.data.version() == record.key.material_version
}

#[cfg(test)]
mod tests {
    mod shared_buffer_tests;
    use super::*;
    use crate::graph::extracted::{ItemShaderFeatures, MaterialClassification};
    use crate::settings::{RendererInitConfig, RendererSettings};
    use crate::test_support::SharedTestContext as WgpuContext;
    use myth_assets::GeometryHandle;
    use myth_resources::BoundingBox;
    use myth_resources::geometry::Geometry;
    use myth_resources::image::{Image, ImageDimension, PixelFormat};
    use myth_resources::material::{AlphaMode, MaterialType, UnlitMaterial};
    use myth_resources::texture::Texture;
    use slotmap::Key;

    fn image_8x8() -> Image {
        Image::new(
            8,
            8,
            1,
            ImageDimension::D2,
            PixelFormat::Rgba8Unorm,
            Some(vec![127; 8 * 8 * 4]),
        )
    }

    fn unlit_with_texture(texture: TextureHandle) -> Material {
        let unlit = UnlitMaterial::new(glam::Vec4::ONE);
        unlit.set_map(Some(texture));
        Material::new(MaterialType::Unlit(unlit))
    }

    fn extracted_item(
        geometry: GeometryHandle,
        geometry_asset_version: u32,
        geometry_asset_identity: u64,
        material: MaterialHandle,
        material_asset_version: u32,
        material_asset_identity: u64,
        material_version: u64,
    ) -> ExtractedRenderItem {
        ExtractedRenderItem {
            node_handle: myth_scene::NodeHandle::null(),
            world_matrix: glam::Mat4::IDENTITY,
            prev_world_matrix: glam::Mat4::IDENTITY,
            geometry,
            material,
            geometry_asset_version,
            geometry_asset_identity,
            geometry_structure_version: 1,
            geometry_layout_version: 1,
            geometry_topology: wgpu::PrimitiveTopology::TriangleList,
            geometry_index_format: Some(wgpu::IndexFormat::Uint32),
            geometry_index_count: 3,
            geometry_has_morph_targets: false,
            morph: None,
            geometry_has_vertex_attributes: true,
            geometry_has_instanced_attributes: false,
            material_asset_version,
            material_asset_identity,
            material_version,
            material_gpu_scene_compatible: true,
            material_index: 0,
            material_classification: MaterialClassification::empty(),
            skeleton: None,
            item_variant_flags: 0,
            item_shader_features: ItemShaderFeatures::empty(),
            cast_shadows: true,
            receive_shadows: true,
            world_aabb: BoundingBox::default(),
        }
    }

    fn capture_test_plans(
        store: &mut MaterialPlanStore,
        assets: &AssetServer,
        extracted_scene: &ExtractedScene,
        render_lists: &RenderLists,
        geometry_eligibility: GeometryEligibilityResolver<'_>,
    ) -> AssetTextureBatch {
        let mut asset_textures = AssetTextureBatch::new();
        store.capture(
            assets,
            extracted_scene,
            render_lists,
            geometry_eligibility,
            &mut asset_textures,
        );
        asset_textures.capture_requested(assets);
        store.finalize_texture_snapshots(assets, extracted_scene, render_lists, &asset_textures);
        asset_textures
    }

    fn capture_untextured_live_plan(
        assets: &AssetServer,
        geometry: GeometryHandle,
        material: MaterialHandle,
        source_count: usize,
    ) -> (
        ExtractedScene,
        RenderLists,
        MaterialPlanStore,
        AssetTextureBatch,
        Vec<FrameSourceId>,
    ) {
        let (_, geometry_version, geometry_identity) = assets
            .geometries
            .get_entry_with_identity(geometry)
            .expect("geometry missing");
        let (material_owner, material_version, material_identity) = assets
            .materials
            .get_entry_with_identity(material)
            .expect("material missing");
        let material_data_version = material_owner.data.version();
        drop(material_owner);

        let mut extracted_scene = ExtractedScene::new();
        let mut render_lists = RenderLists::new();
        let mut live_sources = Vec::with_capacity(source_count);
        for index in 0..source_count {
            extracted_scene.render_items.push(extracted_item(
                geometry,
                geometry_version,
                geometry_identity,
                material,
                material_version,
                material_identity,
                material_data_version,
            ));
            live_sources
                .push(render_lists.intern_frame_source(
                    super::super::frame::ExtractedSourceId::from_index(index),
                ));
        }

        let mut geometry_frames = super::super::asset_frame::GeometryFrameStore::new();
        geometry_frames.capture_visible(assets, &extracted_scene, &render_lists);
        let mut store = MaterialPlanStore::new();
        let asset_textures = capture_test_plans(
            &mut store,
            assets,
            &extracted_scene,
            &render_lists,
            geometry_frames.eligibility(&extracted_scene, &render_lists),
        );
        (
            extracted_scene,
            render_lists,
            store,
            asset_textures,
            live_sources,
        )
    }

    fn headless_resource_manager() -> ResourceManager {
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

    fn capture_record(
        assets: &AssetServer,
        handle: MaterialHandle,
    ) -> (
        Arc<Material>,
        MaterialFrameRecord,
        Vec<PlannedMaterialTexture>,
    ) {
        let (material, asset_version, asset_identity) = assets
            .materials
            .get_entry_with_identity(handle)
            .expect("material missing");
        let material_version = material.data.version();
        let mut textures = Vec::new();
        material.data.visit_textures(&mut |source| {
            textures.push(PlannedMaterialTexture {
                source: *source,
                asset: match *source {
                    TextureSource::Asset(texture) => {
                        Some(snapshot_asset_texture_state(assets, texture))
                    }
                    TextureSource::Attachment(_, _) => None,
                },
                physical: None,
            });
        });
        let pipeline = Arc::new(MaterialPipelineSnapshot::capture(&material));
        let texture_plan_range = 0..textures.len();
        let record = MaterialFrameRecord {
            live_revision: None,
            key: MaterialPlanKey {
                handle,
                asset_version,
                asset_identity,
                material_version,
            },
            pipeline: Some(pipeline),
            texture_plan_range,
            attempted: false,
            interface: None,
        };
        (material, record, textures)
    }

    #[test]
    fn final_material_publication_gate_is_nonblocking_and_epoch_exact() {
        let material = Material::new_unlit(glam::Vec4::ONE);
        let version = material.data.version();
        let stamp = material.data.canonical_binding_stamp();

        let writer = material.publication_gate().write();
        assert!(!material_publication_is_current(
            &material, version, None, stamp, None
        ));
        drop(writer);
        assert!(material_publication_is_current(
            &material, version, None, stamp, None
        ));

        material
            .as_unlit()
            .expect("expected Unlit material")
            .set_alpha_mode(AlphaMode::Blend);
        assert!(!material_publication_is_current(
            &material, version, None, stamp, None
        ));
    }

    #[test]
    fn pregraph_topology_capture_fails_closed_while_material_writer_is_active() {
        let assets = AssetServer::new();
        let geometry = assets.geometries.add(Geometry::new());
        let (_, geometry_version, geometry_identity) = assets
            .geometries
            .get_entry_with_identity(geometry)
            .expect("geometry missing");
        let material = assets.materials.add(Material::new_unlit(glam::Vec4::ONE));
        let (owner, asset_version, asset_identity) = assets
            .materials
            .get_entry_with_identity(material)
            .expect("material missing");
        let material_version = owner.data.version();

        let mut scene = ExtractedScene::new();
        scene.render_items.push(extracted_item(
            geometry,
            geometry_version,
            geometry_identity,
            material,
            asset_version,
            asset_identity,
            material_version,
        ));
        let mut render_lists = RenderLists::new();
        render_lists.intern_frame_source(super::super::frame::ExtractedSourceId::from_index(0));
        let mut geometry_frames = super::super::asset_frame::GeometryFrameStore::new();
        geometry_frames.capture_visible(&assets, &scene, &render_lists);

        let writer = owner.publication_gate().write();
        let mut store = MaterialPlanStore::new();
        let mut asset_textures = AssetTextureBatch::new();
        store.capture(
            &assets,
            &scene,
            &render_lists,
            geometry_frames.eligibility(&scene, &render_lists),
            &mut asset_textures,
        );
        drop(writer);

        assert!(store.plans.is_empty());
        assert_eq!(store.failed_snapshots, [true]);
        assert!(store.source_plans.get(0).is_none());
    }

    #[test]
    fn generation_stamped_source_join_reuses_capacity_and_wraps_without_stale_publication() {
        let mut join = GenerationStampedSourceJoin::with_capacity(2);
        join.begin(17);
        join.insert(0, MaterialFrameId::from_index(3));
        join.insert(16, MaterialFrameId::from_index(7));
        assert_eq!(join.get(0), Some(MaterialFrameId::from_index(3)));
        assert_eq!(join.get(16), Some(MaterialFrameId::from_index(7)));

        let retained = join.capacity_usage(2).retained_bytes;
        let value_len = join.values.len();
        let stamp_len = join.stamps.len();
        join.clear();
        assert!(join.is_empty());
        assert_eq!(join.capacity_usage(2).active_bytes, 0);
        assert_eq!(join.capacity_usage(2).retained_bytes, retained);
        assert_eq!(join.values.len(), value_len);
        assert_eq!(join.stamps.len(), stamp_len);

        join.begin(2);
        join.insert(1, MaterialFrameId::from_index(11));
        assert_eq!(join.get(0), None, "the prior generation leaked slot zero");
        assert_eq!(join.get(1), Some(MaterialFrameId::from_index(11)));
        assert_eq!(
            join.get(16),
            None,
            "the smaller active domain leaked a tail"
        );

        join.clear();
        join.generation = u32::MAX;
        join.begin(2);
        assert_eq!(join.generation, 1);
        assert!(join.stamps.iter().all(|&stamp| stamp == 0));
        assert_eq!(join.get(0), None);
        assert_eq!(join.get(1), None);
    }

    #[test]
    fn selected_texture_lookup_scales_with_live_selection_not_captured_id() {
        let mut asset_textures = AssetTextureBatch::new();
        let mut high_id = None;
        for index in 0..1_024_u64 {
            let handle = TextureHandle::from(slotmap::KeyData::from_ffi(
                (1_u64 << 32) | index.saturating_add(1),
            ));
            high_id = Some(asset_textures.request(handle));
        }
        let high_id = high_id.expect("high Asset Texture ID missing");
        assert_eq!(high_id.index(), 1_023);

        let mut lookup = SelectedTexturePlanLookup::default();
        lookup.begin();
        assert_eq!(lookup.get_or_insert(high_id, 0), (0, true));
        assert_eq!(lookup.get_or_insert(high_id, 1), (0, false));
        assert_eq!(lookup.slots.len(), 1);
        assert!(
            lookup.slots.capacity() < 64,
            "one high-index live Texture must not allocate the 1,024-entry captured domain"
        );

        let retained = lookup.capacity_usage().retained_bytes;
        lookup.clear();
        assert!(lookup.slots.is_empty());
        assert_eq!(lookup.capacity_usage().retained_bytes, retained);
    }

    #[test]
    fn repeated_sources_share_one_owner_and_exact_warm_pipeline_snapshot() {
        const SOURCE_COUNT: usize = 1_024;

        let assets = AssetServer::new();
        let geometry = assets.geometries.add(Geometry::new());
        let material = assets.materials.add(Material::new_unlit(glam::Vec4::ONE));
        let (_scene, _lists, mut store, mut asset_textures, live_sources) =
            capture_untextured_live_plan(&assets, geometry, material, SOURCE_COUNT);
        let mut resource_manager = headless_resource_manager();

        assert_eq!(store.asset_handles, [material]);
        assert_eq!(store.asset_snapshots.len(), 1);
        assert_eq!(store.plans.len(), 1);
        assert_eq!(store.plan_snapshots.len(), 1);
        assert_eq!(store.snapshot_plans.len(), 1);
        assert_eq!(store.source_snapshots.active_len, SOURCE_COUNT);
        assert_eq!(store.source_plans.active_len, SOURCE_COUNT);
        let shared_plan = store.source_plans.get(0).expect("shared plan missing");
        assert!((0..SOURCE_COUNT).all(|index| store.source_plans.get(index) == Some(shared_plan)));
        assert_eq!(asset_textures.texture_count(), 0);

        assert!(
            store.plans.iter().all(|record| record.pipeline.is_none()),
            "CPU topology capture must not derive pipeline state"
        );
        store.prepare_live(&assets, &mut asset_textures, &mut resource_manager, &[]);
        assert!(
            store.plans.iter().all(|record| record.pipeline.is_none()),
            "an all-dead material domain must not derive a pipeline snapshot"
        );
        assert!(
            resource_manager.get_material(material).is_none(),
            "an all-dead material domain must not publish a GPU material"
        );

        store.prepare_live(
            &assets,
            &mut asset_textures,
            &mut resource_manager,
            &live_sources,
        );
        let first_snapshot = Arc::clone(
            store.plans[0]
                .pipeline
                .as_ref()
                .expect("the first live prepare must derive a pipeline snapshot"),
        );
        let cached_snapshot = Arc::clone(
            &resource_manager
                .get_material(material)
                .expect("the live material was not published")
                .pipeline_snapshot,
        );
        assert!(
            Arc::ptr_eq(&first_snapshot, &cached_snapshot),
            "the frame plan and exact GPU material must share one immutable snapshot"
        );

        let (_next_scene, _next_lists, mut next_store, mut next_textures, next_sources) =
            capture_untextured_live_plan(&assets, geometry, material, 1);
        assert!(
            next_store.plans[0].pipeline.is_none(),
            "a later graph must remain CPU-only until its live set is known"
        );
        next_store.prepare_live(
            &assets,
            &mut next_textures,
            &mut resource_manager,
            &next_sources,
        );
        let next_snapshot = next_store.plans[0]
            .pipeline
            .as_ref()
            .expect("the exact warm material lost its pipeline snapshot");
        assert!(
            Arc::ptr_eq(next_snapshot, &cached_snapshot),
            "an exact persistent GPU material must reuse its canonical snapshot Arc"
        );

        // A writer can become active after topology finalization. Even an
        // exact warm GPU cache cannot authorize a frame-local interface then.
        let (busy_scene, _lists, mut busy_store, mut busy_textures, busy_sources) =
            capture_untextured_live_plan(&assets, geometry, material, 1);
        let owner = assets.materials.get(material).expect("material missing");
        let writer = owner.publication_gate().write();
        busy_store.prepare_live(
            &assets,
            &mut busy_textures,
            &mut resource_manager,
            &busy_sources,
        );
        assert!(busy_store.interfaces.is_empty());
        assert!(busy_store.plans[0].pipeline.is_none());
        assert!(
            busy_store
                .resolver()
                .prepared_material(busy_sources[0], &busy_scene.render_items[0])
                .is_none(),
            "a late writer must close the source join despite the warm cache"
        );
        assert!(Arc::ptr_eq(
            &resource_manager
                .get_material(material)
                .unwrap()
                .pipeline_snapshot,
            &cached_snapshot,
        ));
        drop(writer);

        let (fresh_scene, _lists, mut fresh_store, mut fresh_textures, fresh_sources) =
            capture_untextured_live_plan(&assets, geometry, material, 1);
        fresh_store.prepare_live(
            &assets,
            &mut fresh_textures,
            &mut resource_manager,
            &fresh_sources,
        );
        assert_eq!(fresh_store.interfaces.len(), 1);
        assert!(
            fresh_store
                .resolver()
                .prepared_material(fresh_sources[0], &fresh_scene.render_items[0])
                .is_some(),
            "a released writer must not poison the next graph attempt"
        );
        assert!(Arc::ptr_eq(
            fresh_store.plans[0].pipeline.as_ref().unwrap(),
            &cached_snapshot,
        ));
    }

    #[test]
    fn material_and_skybox_share_one_cross_storage_texture_snapshot() {
        let assets = AssetServer::new();
        let geometry = assets.geometries.add(Geometry::new());
        let (_, geometry_version, geometry_identity) = assets
            .geometries
            .get_entry_with_identity(geometry)
            .expect("geometry missing");
        let image = assets.images.add(image_8x8());
        let texture = assets
            .textures
            .add(Texture::new_2d(Some("shared material and skybox"), image));
        let material = assets.materials.add(unlit_with_texture(texture));
        let (material_owner, material_version, material_identity) = assets
            .materials
            .get_entry_with_identity(material)
            .expect("material missing");
        let material_data_version = material_owner.data.version();
        drop(material_owner);
        let mut extracted_scene = ExtractedScene::new();
        extracted_scene.render_items.push(extracted_item(
            geometry,
            geometry_version,
            geometry_identity,
            material,
            material_version,
            material_identity,
            material_data_version,
        ));
        let mut render_lists = RenderLists::new();
        let source =
            render_lists.intern_frame_source(super::super::frame::ExtractedSourceId::from_index(0));
        render_lists.insert_opaque(super::super::frame::RenderIntent {
            source,
            geometry_handle: geometry,
            material_handle: material,
            material_index: 0,
            distance_sq: 0.0,
        });

        let mut geometry_frames = super::super::asset_frame::GeometryFrameStore::new();
        geometry_frames.capture_visible(&assets, &extracted_scene, &render_lists);
        let mut store = MaterialPlanStore::new();
        let mut asset_textures = AssetTextureBatch::new();
        store.capture(
            &assets,
            &extracted_scene,
            &render_lists,
            geometry_frames.eligibility(&extracted_scene, &render_lists),
            &mut asset_textures,
        );

        let texture_plan_range = store.plans[0].texture_plan_range.clone();
        assert_eq!(texture_plan_range.len(), 1);
        let material_texture_plan =
            store.texture_plan_ids[texture_plan_range.clone()][0].expect("asset texture plan");
        let skybox_texture_plan = asset_textures.request(texture);
        assert_eq!(material_texture_plan, skybox_texture_plan);
        assert_eq!(
            &store.texture_plan_ids[texture_plan_range],
            &[Some(skybox_texture_plan)]
        );
        asset_textures.capture_requested(&assets);
        assert_eq!(asset_textures.texture_count(), 1);
        assert_eq!(asset_textures.image_count(), 1);
        assert!(
            asset_textures
                .texture_owner(material_texture_plan)
                .is_some()
        );
        assert!(asset_textures.image_owner(material_texture_plan).is_some());
        store.finalize_texture_snapshots(&assets, &extracted_scene, &render_lists, &asset_textures);
        assert!(store.source_plans.get(source.index()).is_some());
        assert!(
            asset_textures
                .state(material_texture_plan)
                .is_some_and(|state| state.ready.is_some())
        );
    }

    #[test]
    fn opaque_recipe_includes_every_deduplicated_gpu_bin_representative() {
        let assets = AssetServer::new();
        let geometry = assets.geometries.add(Geometry::new());
        let (_, geometry_version, geometry_identity) = assets
            .geometries
            .get_entry_with_identity(geometry)
            .expect("geometry missing");

        let first_image = assets.images.add(image_8x8());
        let second_image = assets.images.add(image_8x8());
        let first_texture = assets
            .textures
            .add(Texture::new_2d(Some("GPU bin texture A"), first_image));
        let second_texture = assets
            .textures
            .add(Texture::new_2d(Some("GPU bin texture B"), second_image));
        let first_material = assets.materials.add(unlit_with_texture(first_texture));
        let second_material = assets.materials.add(unlit_with_texture(second_texture));

        let material_stamp = |handle| {
            let (owner, version, identity) = assets
                .materials
                .get_entry_with_identity(handle)
                .expect("material missing");
            (version, identity, owner.data.version())
        };
        let first_stamp = material_stamp(first_material);
        let second_stamp = material_stamp(second_material);
        let mut extracted_scene = ExtractedScene::new();
        extracted_scene.render_items.push(extracted_item(
            geometry,
            geometry_version,
            geometry_identity,
            first_material,
            first_stamp.0,
            first_stamp.1,
            first_stamp.2,
        ));
        extracted_scene.render_items.push(extracted_item(
            geometry,
            geometry_version,
            geometry_identity,
            second_material,
            second_stamp.0,
            second_stamp.1,
            second_stamp.2,
        ));

        let mut render_lists = RenderLists::new();
        let first = render_lists.append_gpu_opaque_representative(
            super::super::frame::ExtractedSourceId::from_index(0),
        );
        let second = render_lists.append_gpu_opaque_representative(
            super::super::frame::ExtractedSourceId::from_index(1),
        );
        assert_eq!(
            render_lists.append_gpu_opaque_representative(
                super::super::frame::ExtractedSourceId::from_index(0),
            ),
            first
        );
        assert_eq!(
            render_lists
                .gpu_opaque_representatives()
                .collect::<Vec<_>>(),
            [first, second]
        );

        let mut geometry_frames = super::super::asset_frame::GeometryFrameStore::new();
        geometry_frames.capture_visible(&assets, &extracted_scene, &render_lists);
        let mut store = MaterialPlanStore::new();
        let asset_textures = capture_test_plans(
            &mut store,
            &assets,
            &extracted_scene,
            &render_lists,
            geometry_frames.eligibility(&extracted_scene, &render_lists),
        );
        assert!(store.source_plans.get(first.index()).is_some());
        assert!(store.source_plans.get(second.index()).is_some());

        let recipes = store.take_topology_recipes();
        let opaque = recipes
            .iter()
            .find(|recipe| matches!(recipe.key, DrawPlanKey::Opaque))
            .expect("opaque topology recipe missing");
        let textures = recipes.textures(opaque);
        assert_eq!(textures.len(), 2);
        assert!(
            textures
                .iter()
                .any(|planned| planned.snapshot.texture_handle == first_texture)
        );
        assert!(
            textures
                .iter()
                .any(|planned| planned.snapshot.texture_handle == second_texture)
        );
        assert_eq!(asset_textures.texture_count(), 2);
    }

    #[test]
    fn material_aba_before_texture_finalize_publishes_no_source_or_topology() {
        let assets = AssetServer::new();
        let geometry = assets.geometries.add(Geometry::new());
        let (_, geometry_version, geometry_identity) = assets
            .geometries
            .get_entry_with_identity(geometry)
            .expect("geometry missing");
        let image = assets.images.add(image_8x8());
        let texture = assets
            .textures
            .add(Texture::new_2d(Some("replaced material texture"), image));
        let material = assets.materials.add(unlit_with_texture(texture));
        let (material_owner, material_version, material_identity) = assets
            .materials
            .get_entry_with_identity(material)
            .expect("material missing");
        let material_data_version = material_owner.data.version();
        drop(material_owner);

        let mut extracted_scene = ExtractedScene::new();
        extracted_scene.render_items.push(extracted_item(
            geometry,
            geometry_version,
            geometry_identity,
            material,
            material_version,
            material_identity,
            material_data_version,
        ));
        let mut render_lists = RenderLists::new();
        let source =
            render_lists.intern_frame_source(super::super::frame::ExtractedSourceId::from_index(0));
        render_lists.insert_opaque(super::super::frame::RenderIntent {
            source,
            geometry_handle: geometry,
            material_handle: material,
            material_index: 0,
            distance_sq: 0.0,
        });

        let mut geometry_frames = super::super::asset_frame::GeometryFrameStore::new();
        geometry_frames.capture_visible(&assets, &extracted_scene, &render_lists);
        let mut store = MaterialPlanStore::new();
        let mut asset_textures = AssetTextureBatch::new();
        store.capture(
            &assets,
            &extracted_scene,
            &render_lists,
            geometry_frames.eligibility(&extracted_scene, &render_lists),
            &mut asset_textures,
        );
        assert_eq!(
            asset_textures.id(texture),
            Some(store.texture_plan_ids[0].unwrap())
        );

        assets
            .materials
            .insert_ready(material, Material::new_unlit(glam::Vec4::ONE));
        let (_, replacement_version, replacement_identity) = assets
            .materials
            .get_entry_with_identity(material)
            .expect("replacement material missing");
        assert_eq!(replacement_version, material_version);
        assert_ne!(replacement_identity, material_identity);

        asset_textures.capture_requested(&assets);
        store.finalize_texture_snapshots(&assets, &extracted_scene, &render_lists, &asset_textures);
        let recipes = store.take_topology_recipes();
        let opaque = recipes
            .iter()
            .find(|recipe| matches!(recipe.key, DrawPlanKey::Opaque))
            .expect("opaque topology recipe missing");

        assert!(store.source_plans.get(source.index()).is_none());
        assert!(
            recipes.textures(opaque).is_empty(),
            "a replaced Material must not publish topology from its retained old owner"
        );
    }

    #[test]
    fn unique_material_capacity_releases_owners_and_trims_after_clear() {
        const MATERIAL_COUNT: usize = 512;

        let assets = AssetServer::new();
        let geometry = assets.geometries.add(Geometry::new());
        let (_, geometry_version, geometry_identity) = assets
            .geometries
            .get_entry_with_identity(geometry)
            .expect("geometry missing");
        let mut first_material_owner = None;
        let mut extracted_scene = ExtractedScene::new();
        let mut render_lists = RenderLists::new();
        for index in 0..MATERIAL_COUNT {
            let material = assets.materials.add(Material::new_unlit(glam::Vec4::ONE));
            let (owner, asset_version, asset_identity) = assets
                .materials
                .get_entry_with_identity(material)
                .expect("material missing");
            let material_version = owner.data.version();
            if index == 0 {
                first_material_owner = Some(Arc::clone(&owner));
            }
            extracted_scene.render_items.push(extracted_item(
                geometry,
                geometry_version,
                geometry_identity,
                material,
                asset_version,
                asset_identity,
                material_version,
            ));
            render_lists
                .intern_frame_source(super::super::frame::ExtractedSourceId::from_index(index));
        }
        let first_material_owner = first_material_owner.expect("first material owner missing");
        let owner_count_before_capture = Arc::strong_count(&first_material_owner);

        let mut geometry_frames = super::super::asset_frame::GeometryFrameStore::new();
        geometry_frames.capture_visible(&assets, &extracted_scene, &render_lists);
        let mut store = MaterialPlanStore::new();
        let mut asset_textures = AssetTextureBatch::new();
        store.capture(
            &assets,
            &extracted_scene,
            &render_lists,
            geometry_frames.eligibility(&extracted_scene, &render_lists),
            &mut asset_textures,
        );
        asset_textures.capture_requested(&assets);
        store.finalize_texture_snapshots(&assets, &extracted_scene, &render_lists, &asset_textures);

        let populated = store.capacity_usage();
        assert!(populated.active_bytes > 0);
        assert!(populated.retained_bytes >= populated.active_bytes);
        assert_eq!(
            Arc::strong_count(&first_material_owner),
            owner_count_before_capture + 1
        );

        store.clear();
        let released = store.capacity_usage();
        assert!(store.is_empty());
        assert_eq!(released.active_bytes, 0);
        assert_eq!(released.retained_bytes, populated.retained_bytes);
        assert_eq!(
            Arc::strong_count(&first_material_owner),
            owner_count_before_capture,
            "clearing the graph attempt must release every exact Material owner"
        );

        store.trim_capacity(released.baseline_bytes, released.retained_bytes);
        let trimmed = store.capacity_usage();
        assert!(trimmed.retained_bytes < released.retained_bytes);
        assert!(trimmed.retained_bytes >= trimmed.baseline_bytes);
    }

    #[test]
    fn source_join_is_bounded_to_visible_and_never_inherits_stale_geometry() {
        {
            let assets = AssetServer::new();
            let extracted_scene = ExtractedScene::new();
            let mut render_lists = RenderLists::new();
            render_lists.intern_frame_source(super::super::frame::ExtractedSourceId::from_index(7));
            render_lists.intern_frame_source(super::super::frame::ExtractedSourceId::from_index(
                1_000_000,
            ));

            let mut geometry_frames = super::super::asset_frame::GeometryFrameStore::new();
            geometry_frames.capture_visible(&assets, &extracted_scene, &render_lists);
            let mut store = MaterialPlanStore::new();
            let _asset_textures = capture_test_plans(
                &mut store,
                &assets,
                &extracted_scene,
                &render_lists,
                geometry_frames.eligibility(&extracted_scene, &render_lists),
            );

            assert_eq!(render_lists.frame_source_count(), 2);
            assert_eq!(store.source_plans.active_len, 2);
            assert!((0..2).all(|index| store.source_plans.get(index).is_none()));
        }

        {
            let assets = AssetServer::new();
            let valid_geometry = assets.geometries.add(Geometry::new());
            let stale_geometry = assets.geometries.add(Geometry::new());
            let (_, valid_version, valid_identity) = assets
                .geometries
                .get_entry_with_identity(valid_geometry)
                .expect("valid geometry missing");
            let (_, stale_version, stale_identity) = assets
                .geometries
                .get_entry_with_identity(stale_geometry)
                .expect("stale geometry missing");
            let material = assets.materials.add(Material::new_unlit(glam::Vec4::ONE));
            let (material_asset, material_version, material_identity) = assets
                .materials
                .get_entry_with_identity(material)
                .expect("material missing");
            let data_version = material_asset.data.version();
            drop(material_asset);

            // Preserve the extracted stamp while replacing the slot with a new
            // same-version owner before the graph-build qualification batch.
            assets
                .geometries
                .insert_ready(stale_geometry, Geometry::new());
            assert_eq!(assets.geometries.get_version(stale_geometry), Some(1));

            let mut extracted_scene = ExtractedScene::new();
            extracted_scene.render_items.push(extracted_item(
                valid_geometry,
                valid_version,
                valid_identity,
                material,
                material_version,
                material_identity,
                data_version,
            ));
            extracted_scene.render_items.push(extracted_item(
                stale_geometry,
                stale_version,
                stale_identity,
                material,
                material_version,
                material_identity,
                data_version,
            ));
            let mut render_lists = RenderLists::new();
            let valid_source = render_lists
                .intern_frame_source(super::super::frame::ExtractedSourceId::from_index(0));
            let stale_source = render_lists
                .intern_frame_source(super::super::frame::ExtractedSourceId::from_index(1));

            let mut geometry_frames = super::super::asset_frame::GeometryFrameStore::new();
            geometry_frames.capture_visible(&assets, &extracted_scene, &render_lists);
            let mut store = MaterialPlanStore::new();
            let _asset_textures = capture_test_plans(
                &mut store,
                &assets,
                &extracted_scene,
                &render_lists,
                geometry_frames.eligibility(&extracted_scene, &render_lists),
            );

            assert!(store.source_plans.get(valid_source.index()).is_some());
            assert!(store.source_plans.get(stale_source.index()).is_none());
            assert_eq!(store.plans.len(), 1);

            // The stale source must also leave no failed material-key poison when
            // it appears before the valid source in stable frame order.
            let mut reversed_lists = RenderLists::new();
            let stale_first = reversed_lists
                .intern_frame_source(super::super::frame::ExtractedSourceId::from_index(1));
            let valid_second = reversed_lists
                .intern_frame_source(super::super::frame::ExtractedSourceId::from_index(0));
            let mut reversed_geometry = super::super::asset_frame::GeometryFrameStore::new();
            reversed_geometry.capture_visible(&assets, &extracted_scene, &reversed_lists);
            let mut reversed_store = MaterialPlanStore::new();
            let _reversed_asset_textures = capture_test_plans(
                &mut reversed_store,
                &assets,
                &extracted_scene,
                &reversed_lists,
                reversed_geometry.eligibility(&extracted_scene, &reversed_lists),
            );
            assert!(
                reversed_store
                    .source_plans
                    .get(stale_first.index())
                    .is_none()
            );
            assert!(
                reversed_store
                    .source_plans
                    .get(valid_second.index())
                    .is_some()
            );
            assert_eq!(reversed_store.plans.len(), 1);
        }

        {
            let assets = AssetServer::new();
            let geometry = assets.geometries.add(Geometry::new());
            let (_, geometry_version, geometry_identity) = assets
                .geometries
                .get_entry_with_identity(geometry)
                .expect("geometry missing");
            let image = assets.images.add(image_8x8());
            let texture = assets
                .textures
                .add(Texture::new_2d(Some("stale geometry texture"), image));
            let material = assets.materials.add(unlit_with_texture(texture));
            let (material_asset, material_version, material_identity) = assets
                .materials
                .get_entry_with_identity(material)
                .expect("material missing");
            let data_version = material_asset.data.version();
            drop(material_asset);

            assets.geometries.insert_ready(geometry, Geometry::new());
            let mut extracted_scene = ExtractedScene::new();
            extracted_scene.render_items.push(extracted_item(
                geometry,
                geometry_version,
                geometry_identity,
                material,
                material_version,
                material_identity,
                data_version,
            ));
            let mut render_lists = RenderLists::new();
            let source = render_lists
                .intern_frame_source(super::super::frame::ExtractedSourceId::from_index(0));
            render_lists.insert_opaque(super::super::frame::RenderIntent {
                source,
                geometry_handle: geometry,
                material_handle: material,
                material_index: 0,
                distance_sq: 0.0,
            });

            let mut geometry_frames = super::super::asset_frame::GeometryFrameStore::new();
            geometry_frames.capture_visible(&assets, &extracted_scene, &render_lists);
            let mut store = MaterialPlanStore::new();
            let _asset_textures = capture_test_plans(
                &mut store,
                &assets,
                &extracted_scene,
                &render_lists,
                geometry_frames.eligibility(&extracted_scene, &render_lists),
            );
            let recipes = store.take_topology_recipes();
            let opaque = recipes
                .iter()
                .find(|recipe| matches!(recipe.key, DrawPlanKey::Opaque))
                .expect("opaque topology recipe missing");

            assert!(store.source_plans.get(source.index()).is_none());
            assert!(store.plans.is_empty());
            assert!(
                recipes.textures(opaque).is_empty(),
                "a stale-only source must not register Asset Texture upload or mipmap topology"
            );
        }
    }

    #[test]
    fn post_candidate_drift_matrix_is_atomic_and_fresh_attempts_recover() {
        #[derive(Clone, Copy, Debug)]
        enum Drift {
            AssetAba,
            TopologyEpoch,
            UniformStamp,
        }

        let assets = AssetServer::new();
        let geometry = assets.geometries.add(Geometry::new());
        let mut resource_manager = headless_resource_manager();

        for drift in [Drift::AssetAba, Drift::TopologyEpoch, Drift::UniformStamp] {
            let material = assets.materials.add(Material::new_unlit(glam::Vec4::ONE));
            let material_owner = assets.materials.get(material).expect("material missing");
            let captured_epoch = material_owner.data.version();
            let captured_binding_stamp = material_owner
                .data
                .canonical_binding_stamp()
                .expect("built-in material must expose a canonical binding stamp");
            let (scene, _lists, mut store, mut textures, sources) =
                capture_untextured_live_plan(&assets, geometry, material, 1);

            store.prepare_live_with_hook(
                &assets,
                &mut textures,
                &mut resource_manager,
                &sources,
                |resources| {
                    assert!(resources.get_material(material).is_none());
                    match drift {
                        Drift::AssetAba => {
                            assets.materials.insert_ready(
                                material,
                                Material::new_unlit(glam::Vec4::splat(0.5)),
                            );
                        }
                        Drift::TopologyEpoch => material_owner
                            .as_unlit()
                            .expect("expected unlit material")
                            .set_alpha_mode(AlphaMode::Blend),
                        Drift::UniformStamp => material_owner
                            .as_unlit()
                            .expect("expected unlit material")
                            .set_color(glam::Vec4::splat(0.25)),
                    }
                },
            );

            if matches!(drift, Drift::UniformStamp) {
                assert_eq!(material_owner.data.version(), captured_epoch);
                assert_ne!(
                    material_owner.data.canonical_binding_stamp(),
                    Some(captured_binding_stamp)
                );
            }
            assert!(
                resource_manager.get_material(material).is_none(),
                "{drift:?} published a rejected candidate"
            );
            assert!(store.interfaces.is_empty(), "{drift:?}");
            assert!(store.plans[0].interface.is_none(), "{drift:?}");
            assert!(
                store
                    .resolver()
                    .prepared_material(sources[0], &scene.render_items[0])
                    .is_none(),
                "{drift:?} left the source join open"
            );

            let (fresh_scene, _lists, mut fresh_store, mut fresh_textures, fresh_sources) =
                capture_untextured_live_plan(&assets, geometry, material, 1);
            fresh_store.prepare_live(
                &assets,
                &mut fresh_textures,
                &mut resource_manager,
                &fresh_sources,
            );
            assert!(
                resource_manager.get_material(material).is_some(),
                "{drift:?}"
            );
            assert_eq!(fresh_store.interfaces.len(), 1, "{drift:?}");
            assert!(
                fresh_store
                    .resolver()
                    .prepared_material(fresh_sources[0], &fresh_scene.render_items[0])
                    .is_some(),
                "{drift:?} poisoned the next graph attempt"
            );
        }
    }

    #[test]
    fn post_reservation_gate_rejects_second_chunk_drift_without_shifting_interfaces() {
        const MATERIAL_COUNT: usize = 65;

        let assets = AssetServer::new();
        let geometry = assets.geometries.add(Geometry::new());
        let (_, geometry_version, geometry_identity) = assets
            .geometries
            .get_entry_with_identity(geometry)
            .expect("geometry missing");
        let mut materials = Vec::with_capacity(MATERIAL_COUNT);
        let mut extracted_scene = ExtractedScene::new();
        let mut render_lists = RenderLists::new();
        let mut live_sources = Vec::with_capacity(MATERIAL_COUNT);

        for index in 0..MATERIAL_COUNT {
            let material = assets.materials.add(Material::new_unlit(glam::Vec4::ONE));
            let (owner, asset_version, asset_identity) = assets
                .materials
                .get_entry_with_identity(material)
                .expect("material missing");
            let material_version = owner.data.version();
            drop(owner);
            materials.push(material);
            extracted_scene.render_items.push(extracted_item(
                geometry,
                geometry_version,
                geometry_identity,
                material,
                asset_version,
                asset_identity,
                material_version,
            ));
            live_sources
                .push(render_lists.intern_frame_source(
                    super::super::frame::ExtractedSourceId::from_index(index),
                ));
        }

        let mut geometry_frames = super::super::asset_frame::GeometryFrameStore::new();
        geometry_frames.capture_visible(&assets, &extracted_scene, &render_lists);
        let mut store = MaterialPlanStore::new();
        let mut asset_textures = capture_test_plans(
            &mut store,
            &assets,
            &extracted_scene,
            &render_lists,
            geometry_frames.eligibility(&extracted_scene, &render_lists),
        );
        let mut resource_manager = headless_resource_manager();
        let drifting = materials[MATERIAL_COUNT - 1];
        let drifting_owner = assets.materials.get(drifting).expect("material missing");

        store.prepare_live_with_publication_hook(
            &assets,
            &mut asset_textures,
            &mut resource_manager,
            &live_sources,
            |_| {
                drifting_owner
                    .as_unlit()
                    .expect("expected unlit material")
                    .set_alpha_mode(AlphaMode::Blend);
            },
        );

        assert_eq!(store.plans.len(), MATERIAL_COUNT);
        assert_eq!(store.interfaces.len(), MATERIAL_COUNT - 1);
        for index in 0..(MATERIAL_COUNT - 1) {
            assert!(resource_manager.get_material(materials[index]).is_some());
            assert!(
                store
                    .resolver()
                    .prepared_material(live_sources[index], &extracted_scene.render_items[index])
                    .is_some()
            );
        }
        assert!(resource_manager.get_material(drifting).is_none());
        assert!(store.plans[MATERIAL_COUNT - 1].interface.is_none());
        assert!(
            store
                .resolver()
                .prepared_material(
                    live_sources[MATERIAL_COUNT - 1],
                    &extracted_scene.render_items[MATERIAL_COUNT - 1],
                )
                .is_none(),
            "the rejected second-chunk candidate must not shift an interface ID"
        );
    }

    #[test]
    fn exact_snapshot_rejects_pending_texture_aba_and_material_generation_mixing() {
        {
            let assets = AssetServer::new();
            let first_missing = ImageHandle::from(slotmap::KeyData::from_ffi(0x301));
            let second_missing = ImageHandle::from(slotmap::KeyData::from_ffi(0x302));
            let texture = assets
                .textures
                .add(Texture::new_2d(Some("pending A"), first_missing));
            let material = assets.materials.add(unlit_with_texture(texture));
            let (material_owner, record, textures) = capture_record(&assets, material);
            assert!(textures[0].asset.unwrap().ready.is_none());
            assert!(material_plan_is_current(
                &assets,
                &material_owner,
                &record,
                &textures
            ));

            assets
                .textures
                .insert_ready(texture, Texture::new_2d(Some("pending B"), second_missing));
            assert!(
                !material_plan_is_current(&assets, &material_owner, &record, &textures),
                "two unavailable states with different exact identities must not compare equal"
            );
        }

        {
            let assets = AssetServer::new();
            let material = assets.materials.add(Material::new_unlit(glam::Vec4::ONE));
            let (material_owner, record, textures) = capture_record(&assets, material);
            assert_eq!(
                record.pipeline.as_deref().unwrap().settings().alpha_mode,
                AlphaMode::Opaque
            );

            let current = assets.materials.get(material).expect("material missing");
            current
                .as_unlit()
                .expect("expected unlit material")
                .set_alpha_mode(AlphaMode::Blend);

            assert_eq!(
                record.pipeline.as_deref().unwrap().settings().alpha_mode,
                AlphaMode::Opaque,
                "the representative is immutable even when the live asset mutates"
            );
            assert!(
                !material_plan_is_current(&assets, &material_owner, &record, &textures),
                "a mixed snapshot must be rejected instead of being published"
            );
        }
    }

    #[test]
    fn planned_material_consumes_graph_binding_without_legacy_mip_queue() {
        let wgpu = pollster::block_on(WgpuContext::new_headless(
            &RendererInitConfig::default(),
            &RendererSettings::default(),
            8,
            8,
            None,
        ))
        .expect("headless GPU context required");
        let mut resource_manager = ResourceManager::new(wgpu.device.clone(), wgpu.queue.clone(), 1);
        let assets = AssetServer::new();
        let image = assets.images.add(image_8x8());
        let mut texture_asset = Texture::new_2d(Some("planned mipped texture"), image);
        texture_asset.generate_mipmaps = true;
        texture_asset.sampler.mag_filter = wgpu::FilterMode::Nearest;
        let texture = assets.textures.add(texture_asset);
        let material = assets.materials.add(unlit_with_texture(texture));
        let (material_owner, record, mut textures) = capture_record(&assets, material);
        let snapshot = textures[0]
            .asset
            .and_then(|state| state.ready)
            .expect("ready texture snapshot missing");

        let materialization =
            resource_manager.materialize_asset_texture_for_graph(&assets, snapshot);
        assert!(materialization.texture.is_some());
        assert!(materialization.mipmap_request.is_some());
        assert!(resource_manager.take_mipmap_requests().is_empty());
        textures[0].physical = materialization
            .texture
            .as_ref()
            .map(crate::core::gpu::MaterializedAssetTexture::physical_binding);
        let topology: Vec<_> = textures.iter().map(|texture| texture.source).collect();
        let mut recipe = PlannedMaterialRecipe::new();
        recipe
            .capture(
                &material_owner,
                record.key.material_version,
                &topology,
                None,
                None,
                None,
            )
            .expect("cold material recipe capture failed");
        let mut candidates = PlannedMaterialCandidateBatch::new();
        let candidate = resource_manager.prepare_planned_material_candidate(
            &mut candidates,
            record.key.handle,
            record.key.asset_version,
            record.key.asset_identity,
            record.key.material_version,
            (&recipe, recipe.captured_storage()),
            &textures,
        );
        resource_manager.publish_planned_material_candidates(&mut candidates, &[true]);
        assert!(candidates.result(candidate));
        assert!(resource_manager.get_material(material).is_some());
        assert!(
            resource_manager.take_mipmap_requests().is_empty(),
            "planned BindGroup rebuild rediscovered a legacy texture producer"
        );

        let mut warm_candidates = PlannedMaterialCandidateBatch::new();
        let (pipeline, canonical_stamp) = resource_manager
            .exact_material_recipe_cache(
                record.key.handle,
                record.key.asset_version,
                record.key.asset_identity,
                record.key.material_version,
                &textures,
            )
            .expect("published Material cache metadata missing");
        assert!(canonical_stamp.is_some());
        recipe
            .capture(
                &material_owner,
                record.key.material_version,
                &topology,
                Some(pipeline),
                canonical_stamp,
                None,
            )
            .expect("warm material recipe capture failed");
        let warm = resource_manager.prepare_planned_material_candidate(
            &mut warm_candidates,
            record.key.handle,
            record.key.asset_version,
            record.key.asset_identity,
            record.key.material_version,
            (&recipe, recipe.captured_storage()),
            &textures,
        );
        assert!(warm_candidates.used_canonical_fast_path(warm));
        assert!(warm_candidates.reuses_existing(warm));

        let mut changed_physical = textures.clone();
        changed_physical[0].physical = None;
        let (_, fast_stamp) = resource_manager
            .exact_material_recipe_cache(
                record.key.handle,
                record.key.asset_version,
                record.key.asset_identity,
                record.key.material_version,
                &changed_physical,
            )
            .expect("exact pipeline metadata should remain reusable");
        assert!(
            fast_stamp.is_none(),
            "a changed Texture physical generation must force generic Group 1 preparation"
        );
    }
}
