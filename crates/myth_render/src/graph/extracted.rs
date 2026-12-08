//! Render Extract Phase
//!
//! Extract CPU-side inputs for a scene publication. Physical draw preparation
//! consumes the selected geometry and morph weights from each render item.
//!
//! # Design Principles
//! - Only copy "minimal data" needed for rendering, don't copy actual Mesh/Material resources
//! - Extract ALL active meshes without frustum culling (culling is deferred to the Cull phase)
//! - Share immutable pose data across views
//! - Carry cache IDs to avoid repeated lookups each frame
//! - Single source of truth: one `render_items` list consumed by all `RenderView`s

mod owned_rows;
mod render_branches;
use owned_rows::PublishedRows;
pub use owned_rows::RenderRows;
use render_branches::RenderBranches;
use std::sync::atomic::AtomicU64;
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, LazyLock};

use glam::{Mat4, Vec3};

use crate::graph::frame::{DrawPlanStore, RenderLists};
use crate::graph::gpu_driven_policy::GpuDrivenWorkloadSynopsis;
use crate::graph::render_world::{
    PersistentRenderWorld, RenderWorldChangeFlags, RenderWorldConsumerCursor, RenderWorldDelta,
    RenderWorldFullRebuildReason, RenderWorldSourceUpdate, RenderWorldSyncPlan,
    RenderWorldSyncStats, node_order,
};
use crate::graph::render_world::{
    RenderSourceIndex, RenderWorldChangedSource, RenderWorldMembership,
};
use crate::graph::view_pose::ExtractedMorph;
use bitflags::{Flags, bitflags};
use myth_assets::storage::AssetEntry;
use myth_assets::{AssetServer, GeometryHandle, MaterialHandle};
#[cfg(feature = "3dgs")]
use myth_resources::GaussianAssetHandle;
use myth_resources::buffer::CpuBuffer;
use myth_resources::geometry::Geometry;
use myth_resources::material::Material;
use myth_resources::material::{AlphaMode, MaterialType};
use myth_resources::shader_defines::ShaderDefines;
use myth_resources::uniforms::{EnvironmentUniforms, GpuLightStorage, LightBufferMetadata};
use myth_resources::{BoundingBox, RenderableMaterialTrait};
use myth_scene::background::BackgroundMode;
use myth_scene::camera::RenderCamera;
use myth_scene::environment::Environment;
use myth_scene::light::{LightKind, ShadowConfig, SpotLight};
use myth_scene::{NodeHandle, Scene, SkeletonKey};
use rustc_hash::{FxHashMap, FxHashSet};
use slotmap::Key;

const SPOT_TIGHT_SPHERE_COS_THRESHOLD: f32 = std::f32::consts::FRAC_1_SQRT_2; // ~ 0.70710678, corresponds to a 90-degree outer cone angle
const LIGHT_SCORE_DISTANCE_FLOOR: f32 = 1.0;

#[inline]
fn refresh_membership_incrementally() -> bool {
    #[cfg(feature = "rdg_bench_support")]
    {
        static FORCE_FULL_EXTRACT: LazyLock<bool> = LazyLock::new(|| {
            std::env::var_os("MYTH_TEST_FULL_VISIBILITY_EXTRACT").is_some_and(|value| value == "1")
        });
        !*FORCE_FULL_EXTRACT
    }
    #[cfg(not(feature = "rdg_bench_support"))]
    {
        true
    }
}

bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub(crate) struct MaterialClassification: u8 {
        const TRANSPARENT = 1 << 0;
        const USES_TRANSMISSION = 1 << 1;
        /// The exact captured material generation may write its depth
        /// attachment when submitted through the transparent draw plan.
        const DEPTH_WRITE = 1 << 2;
        /// The captured main material can draw against incrementally produced depth.
        const FORWARD_OPAQUE_DEPTH = 1 << 3;
    }
}

impl MaterialClassification {
    /// Whether this material belongs to the GPU Scene's opaque domain.
    #[inline]
    pub(crate) fn is_gpu_scene_prefrustum_opaque(self) -> bool {
        !self.intersects(Self::TRANSPARENT | Self::USES_TRANSMISSION)
    }
}

/// Copy-only material state captured under one publication read transaction.
///
/// One entry is shared by every render item using the same material during a
/// rebuild/update transaction. This both prevents mixed classification state
/// and keeps the future parallel gather path from taking a publication lock
/// once per object.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CoherentMaterialFacts {
    pub(crate) publication_revision: u64,
    pub(crate) material_version: u64,
    pub(crate) classification: MaterialClassification,
    pub(crate) casts_shadows: bool,
    pub(crate) gpu_scene_compatible: bool,
    available: bool,
}

impl CoherentMaterialFacts {
    const UNAVAILABLE: Self = Self {
        publication_revision: 0,
        material_version: 0,
        classification: MaterialClassification::empty(),
        casts_shadows: false,
        gpu_scene_compatible: false,
        available: false,
    };
}

/// Capacity-retaining unique-material join for one extraction transaction.
///
/// `HashMap::clear` is O(capacity), which makes a historical 100k-material
/// rebuild poison every later one-object transform update. This scratch tracks
/// only the handles inserted by the current transaction and removes those
/// entries in O(unique active) while retaining capacity for the next rebuild.
#[derive(Default)]
pub(crate) struct MaterialFactScratch {
    captures: FxHashMap<MaterialHandle, CoherentMaterialFacts>,
    touched: Vec<MaterialHandle>,
}

impl MaterialFactScratch {
    fn capture(
        &mut self,
        handle: MaterialHandle,
        material: &AssetEntry<Material>,
        capture_gpu_driven_facts: bool,
    ) -> Option<CoherentMaterialFacts> {
        let Self {
            captures, touched, ..
        } = self;
        match captures.entry(handle) {
            std::collections::hash_map::Entry::Occupied(entry) => {
                let facts = *entry.get();
                facts.available.then_some(facts)
            }
            std::collections::hash_map::Entry::Vacant(entry) => {
                let facts = capture_coherent_material_facts(material, capture_gpu_driven_facts);
                entry.insert(facts.unwrap_or(CoherentMaterialFacts::UNAVAILABLE));
                touched.push(handle);
                facts
            }
        }
    }

    // The facts remain available to graph construction until the next extraction.
    fn begin(&mut self) {
        let Self {
            captures, touched, ..
        } = self;
        if touched.len().saturating_mul(2) >= captures.capacity() {
            // At ordinary load factors this is the same O(unique) work with a
            // cheaper linear control-byte walk than hashing every key again.
            captures.clear();
            touched.clear();
            return;
        }
        for handle in touched.drain(..) {
            // Cleanup must also run when debug assertions are compiled out.
            let removed = captures.remove(&handle);
            debug_assert!(removed.is_some());
        }
        debug_assert!(captures.is_empty());
    }

    fn retained_bytes(&self) -> usize {
        self.captures.capacity().saturating_mul(
            std::mem::size_of::<MaterialHandle>() + std::mem::size_of::<CoherentMaterialFacts>(),
        ) + self
            .touched
            .capacity()
            .saturating_mul(std::mem::size_of::<MaterialHandle>())
    }

    fn is_underutilized(&self) -> bool {
        (self.captures.capacity() > 1024
            && self.touched.len().saturating_mul(4) < self.captures.capacity())
            || (self.touched.capacity() > 1024
                && self.touched.len().saturating_mul(4) < self.touched.capacity())
    }

    fn shrink_to_fit(&mut self) {
        self.captures.shrink_to_fit();
        self.touched.shrink_to_fit();
    }
}

bitflags! {
    /// Canonical two-bit object shader variant captured during extraction.
    ///
    /// These are the only item-local defines consumed by scene pipelines.
    /// Keeping this POD selector on every item avoids allocating, hashing, and
    /// later dropping one `ShaderDefines` Vec per extracted object.
    #[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Hash)]
    pub struct ItemShaderFeatures: u8 {
        const HAS_SKINNING = 1 << 0;
        const RECEIVE_SHADOWS = 1 << 1;
    }
}

struct ItemShaderVariant {
    defines: ShaderDefines,
}

static ITEM_SHADER_VARIANTS: LazyLock<[ItemShaderVariant; 4]> = LazyLock::new(|| {
    std::array::from_fn(|index| {
        let features = ItemShaderFeatures::from_bits_retain(index as u8);
        let mut defines = ShaderDefines::with_capacity(features.bits().count_ones() as usize);
        if features.contains(ItemShaderFeatures::HAS_SKINNING) {
            defines.set("HAS_SKINNING", "1");
        }
        if features.contains(ItemShaderFeatures::RECEIVE_SHADOWS) {
            defines.set("RECEIVE_SHADOWS", "1");
        }
        ItemShaderVariant { defines }
    })
});

impl ItemShaderFeatures {
    #[inline]
    #[must_use]
    pub fn shader_defines(self) -> &'static ShaderDefines {
        // Only the two shader-semantic bits participate in the canonical
        // variant index. `bitflags` deliberately permits callers to retain
        // unknown bits, and those must not turn this public selector into an
        // out-of-bounds table access.
        let index = usize::from(self.contains(Self::HAS_SKINNING))
            | (usize::from(self.contains(Self::RECEIVE_SHADOWS)) << 1);
        &ITEM_SHADER_VARIANTS[index].defines
    }
}

/// Minimal CPU-only render item.
///
/// Contains all per-object attributes needed for view-independent filtering and culling.
#[derive(Clone)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "the CPU snapshot preserves independent exact scene/asset eligibility facts"
)]
pub struct ExtractedRenderItem {
    /// Node handle (for debugging and cache write-back)
    pub node_handle: NodeHandle,
    /// World transform matrix (64 bytes)
    pub world_matrix: Mat4,

    /// Geometry handle (8 bytes)
    pub geometry: GeometryHandle,
    /// Material handle (8 bytes)
    pub material: MaterialHandle,
    /// Exact loaded asset stamps captured with the CPU snapshot. Public
    /// versions alone can ABA when a reserved slot is repopulated.
    pub(crate) geometry_asset_version: u32,
    pub(crate) geometry_asset_identity: u64,
    /// Coherent geometry facts consumed by the pre-frustum GPU-driven
    /// selector. Backend selection must not reopen the live asset dictionary.
    pub(crate) geometry_structure_version: u64,
    pub(crate) geometry_layout_version: u64,
    pub(crate) geometry_topology: wgpu::PrimitiveTopology,
    pub(crate) geometry_index_format: Option<wgpu::IndexFormat>,
    pub(crate) geometry_index_count: u32,
    pub(crate) geometry_has_morph_targets: bool,
    /// Selected author weights for this mesh and geometry generation.
    pub(crate) morph: Option<Arc<ExtractedMorph>>,
    pub(crate) geometry_has_vertex_attributes: bool,
    pub(crate) geometry_has_instanced_attributes: bool,
    pub(crate) material_asset_version: u32,
    pub(crate) material_asset_identity: u64,
    /// Interior material epoch captured with classification-relevant state.
    pub(crate) material_version: u64,
    pub(crate) material_gpu_scene_compatible: bool,

    /// Copy-only draw classification captured coherently with
    /// `material_version`. Culling consumes these fields without reopening
    /// asset dictionaries. The published recipe uses the same generation.
    pub(crate) material_index: u32,
    pub(crate) material_classification: MaterialClassification,

    /// Exact skeleton selected while the Scene is still borrowed.
    pub(crate) skeleton: Option<SkeletonKey>,

    pub item_variant_flags: u32,

    pub item_shader_features: ItemShaderFeatures,

    pub cast_shadows: bool,
    pub receive_shadows: bool,

    /// World-space axis-aligned bounding box.
    pub world_aabb: BoundingBox,
}

impl ExtractedRenderItem {
    fn companion(
        &self,
        material: MaterialHandle,
        version: u32,
        identity: u64,
        pipeline: u64,
        classification: MaterialClassification,
    ) -> Option<Self> {
        if !classification.contains(MaterialClassification::TRANSPARENT)
            || classification.contains(MaterialClassification::USES_TRANSMISSION)
        {
            return None;
        }
        let mut item = self.clone();
        item.material = material;
        item.material_asset_version = version;
        item.material_asset_identity = identity;
        item.material_version = pipeline;
        item.material_gpu_scene_compatible = false;
        item.material_index = material.data().as_ffi() as u32;
        item.material_classification = classification;
        item.cast_shadows = false;
        Some(item)
    }
    pub(crate) fn set_gpu_facts(&mut self, geometry: &Geometry, compatible_material: bool) {
        let indices = geometry.index_attribute();
        self.geometry_structure_version = geometry.structure_version();
        self.geometry_layout_version = geometry.layout_version();
        self.geometry_index_format = indices.map(|attr| attr.format);
        self.geometry_index_count = indices.map_or(0, |attr| attr.count);
        self.geometry_has_vertex_attributes = !geometry.attributes().is_empty();
        self.material_gpu_scene_compatible = compatible_material;
    }

    #[inline]
    #[must_use]
    pub fn item_shader_defines(&self) -> &'static ShaderDefines {
        self.item_shader_features.shader_defines()
    }
}

/// Scene-owned Gaussian instance facts retained by the persistent render
/// world. The allocation and its stamp come from one asset storage read.
#[cfg(feature = "3dgs")]
#[derive(Debug, Clone)]
pub(crate) struct ExtractedGaussianInstance {
    pub(crate) node_handle: NodeHandle,
    pub(crate) asset_handle: GaussianAssetHandle,
    pub(crate) asset: Option<Arc<myth_resources::gaussian_splat::GaussianAsset>>,
    pub(crate) asset_version: u32,
    pub(crate) asset_identity: u64,
    pub(crate) presentation: myth_scene::GaussianPresentation,
    pub(crate) clip: Option<myth_scene::GaussianClip>,
    pub(crate) lod_constraint: myth_scene::GaussianLodConstraint,
    pub(crate) native_surface: myth_scene::GaussianNativeSurfaceSettings,
    pub(crate) cast_shadows: bool,
    pub(crate) visible: bool,
    pub(crate) world_matrix: Mat4,
    /// Finite top-level asset bounds transformed from source space into world
    /// space. `None` means the asset is unresolved or its transform is not
    /// finite. Presentation-specific runtime expansion is intentionally not
    /// represented by this top-level authority.
    pub(crate) world_aabb: Option<BoundingBox>,
}

#[derive(Clone)]
pub struct ExtractedLight {
    pub id: u64,
    pub color: Vec3,
    pub intensity: f32,
    /// Point/spot distance-falloff exponent; zero preserves range-only lights.
    pub distance_decay: f32,
    pub flags: u32,
    pub cast_shadows: bool,
    pub kind: LightKind,
    pub position: Vec3,
    pub direction: Vec3,
    /// World-space panel half axes; zero for punctual lights.
    pub area_half_width: Vec3,
    pub area_half_height: Vec3,
    pub shadow: Option<ShadowConfig>,
}

impl ExtractedLight {
    #[inline]
    #[must_use]
    pub fn is_directional(&self) -> bool {
        matches!(self.kind, LightKind::Directional(_))
    }

    /// Point lights and the central-projection area approximation share the
    /// same cube shadow allocation, culling, and receiver depth contract.
    #[inline]
    #[must_use]
    pub(crate) fn uses_cube_shadow(&self) -> bool {
        matches!(self.kind, LightKind::Point(_) | LightKind::RectArea(_))
    }

    /// Resolve the kind-specific default before allocation and receiver packing.
    #[must_use]
    pub(crate) fn effective_shadow_config(&self) -> ShadowConfig {
        self.shadow
            .clone()
            .unwrap_or_else(|| {
                if matches!(self.kind, LightKind::RectArea(_)) {
                    ShadowConfig::for_rect_area()
                } else {
                    ShadowConfig::default()
                }
            })
            .sanitized()
    }

    #[inline]
    #[must_use]
    pub fn local_range(&self) -> f32 {
        match &self.kind {
            LightKind::Point(point) => point.range,
            LightKind::Spot(spot) => spot.range,
            LightKind::RectArea(area) => area.range,
            LightKind::Directional(_) => 0.0,
        }
    }

    /// Conservative influence radius including the transformed panel extent.
    #[inline]
    #[must_use]
    pub(crate) fn bounding_radius(&self) -> f32 {
        extracted_light_radius(self)
    }
}

/// Extracted skeleton data
#[derive(Clone)]
pub struct ExtractedSkeleton {
    pub skeleton_key: SkeletonKey,
}

bitflags! {
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
    pub struct SceneFeatures: u32 {
        const HAS_SHADOWS = 1 << 0;
        const USE_SSAO = 1 << 1;
        const USE_SSS = 1 << 2;
        const USE_SSR = 1 << 3;
        const USE_CLUSTERED_SHADING = 1 << 4;
        const USE_SSGI = 1 << 5;


        const USE_SCREEN_SPACE_FEATURES = Self::USE_SSS.bits() | Self::USE_SSR.bits();
    }
}

/// Extracted scene data
///
/// This is a lightweight structure containing only the minimal dataset needed
/// for current frame rendering. Physical draw state is kept in a separate,
/// parallel store and populated only when Composer proceeds with rendering.
///
/// # "Single Source of Truth" Design
///
/// `render_items` is the **single, unified list** of all active renderables.
/// No frustum culling is performed during extraction — that is deferred to the
/// Cull phase where each `RenderView` (main camera, shadow cascades, etc.)
/// performs its own culling against this shared list.
pub struct ExtractedScene {
    origin_token: Option<myth_scene::OriginToken>,
    /// All active render items (NOT frustum-culled).
    /// Each `RenderView` in the Cull phase filters and culls from this list.
    pub render_items: RenderRows,
    // Shared draw rows use indices after the ordinary and procedural sources of this view.
    pub(crate) transparent_companions: Arc<[ExtractedRenderItem]>,
    #[cfg(feature = "terrain")]
    terrain_item_start: Option<usize>,
    #[cfg(feature = "terrain")]
    pub(crate) terrain_instances: Vec<crate::terrain::ExtractedTerrainInstance>,
    #[cfg(feature = "terrain")]
    terrain_caster_bounds: Option<BoundingBox>,
    /// Cross-frame CPU authority for the dense render-item table. Scene
    /// journal acknowledgement and GPU-consumer acknowledgement are separate
    /// transactions; abandoned graph attempts therefore cannot lose deltas.
    render_world: PersistentRenderWorld,
    render_world_pending: FxHashMap<NodeHandle, myth_scene::SceneMutationFlags>,
    render_branches: RenderBranches,
    render_world_hierarchy_stack: Vec<NodeHandle>,
    render_world_ordered_changes: Vec<(NodeHandle, myth_scene::SceneMutationFlags)>,
    render_world_changed_sources: Vec<RenderWorldSourceUpdate>,
    render_world_inserted_items: Vec<ExtractedRenderItem>,
    render_world_removed_indices: Vec<usize>,
    /// Unique-material transaction scratch. It is cleared only when render
    /// items are actually refreshed, so a static warm frame remains O(1).
    material_fact_scratch: MaterialFactScratch,
    submitted_world_history: SubmittedWorldHistoryMarker,
    owned_history: OwnedWorldHistory,
    retained_owned_capture: Option<(OwnedRenderSceneCursor, PublishedRows)>,
    render_world_scratch_underutilized_frames: u32,
    /// Whether the current snapshot carries the extra coherent topology and
    /// resource facts needed by GPU-driven preflight. The default CpuDirect
    /// path deliberately leaves these fields inert.
    gpu_driven_facts_captured: bool,
    gpu_driven_synopsis: GpuDrivenWorkloadSynopsis,
    /// Scene's shader macro definitions
    pub scene_id: u32,
    pub scene_variants: SceneFeatures,
    pub scene_defines: ShaderDefines,
    pub background: BackgroundMode,
    pub envvironment: Environment,
    pub has_transmission: bool,
    pub lights: Vec<ExtractedLight>,
    /// Number of local point / spot lights occupying the head segment of `lights`.
    local_light_count: usize,
    /// GPU-visible directional-light payload for the current frame.
    pub directional_light_storage_buffer: CpuBuffer<Vec<GpuLightStorage>>,
    /// GPU-visible local-light payload for the current frame.
    pub local_light_storage_buffer: CpuBuffer<Vec<GpuLightStorage>>,
    /// GPU-visible local-light metadata used by RDG scene-light bindings.
    pub local_light_metadata_buffer: CpuBuffer<LightBufferMetadata>,
    /// GPU-visible environment uniforms for the current frame.
    pub environment_uniforms_buffer: CpuBuffer<EnvironmentUniforms>,

    local_light_upload_cache: Vec<GpuLightStorage>,
    directional_light_upload_cache: Vec<GpuLightStorage>,
}

/// Authoring facts owned by one publication before camera-dependent work.
pub(crate) struct OwnedRenderScene {
    #[cfg(feature = "3dgs")]
    gaussian_instances: Arc<Vec<ExtractedGaussianInstance>>,
    items: Arc<OwnedRenderScenePublication>,
    lights: Vec<ExtractedLight>,
    background: BackgroundMode,
    environment: Environment,
    shader_defines: ShaderDefines,
    origin: myth_scene::OriginToken,
    pub(crate) extraction_stats: RenderWorldSyncStats,
}

/// Exact transport identity, in addition to the authoring frame and
/// producer's internal RenderWorld journal revision. Two extractors can
/// consume the same SceneFrame independently.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) struct OwnedRenderSceneCursor {
    frame: myth_scene::SceneFrameId,
    sequence: u64,
    world: RenderWorldConsumerCursor,
    asset_shape: u64,
}

impl OwnedRenderSceneCursor {
    pub(crate) fn frame_id(self) -> myth_scene::SceneFrameId {
        self.frame
    }
    /// A conservative identity for the dense source geometry, materials and
    /// skeleton selection. Lights, environment and app-supplied resources
    /// have their own authority.
    pub(crate) const fn asset_shape(self) -> u64 {
        self.asset_shape
    }
}

pub(super) struct OwnedRenderSceneDelta {
    base: OwnedRenderSceneCursor,
    pub(super) changes: Vec<RenderWorldChangedSource>,
    pub(super) membership: Option<Arc<RenderWorldMembership>>,
}

pub(super) struct OwnedRenderScenePublication {
    pub(super) source_index: RenderSourceIndex,
    pub(super) cursor: OwnedRenderSceneCursor,
    pub(super) topology_epoch: u64,
    pub(super) shadow_bounds: Option<BoundingBox>,
    workload: GpuDrivenWorkloadSynopsis,
    delta: Option<OwnedRenderSceneDelta>,
    rows: PublishedRows,
}

static NEXT_OWNED_RENDER_SCENE_SEQUENCE: AtomicU64 = AtomicU64::new(1);

impl OwnedRenderScene {
    pub(crate) fn cursor(&self) -> OwnedRenderSceneCursor {
        self.items.cursor
    }

    pub(crate) fn capture_transparent_companions(
        &self,
        assets: &AssetServer,
        requests: &[crate::TransparentCompanion],
    ) -> Arc<[ExtractedRenderItem]> {
        capture_transparent_companions(assets, requests, |node| {
            self.items
                .rows
                .get(self.items.source_index.get(&node)?.index())
        })
    }

    /// Retain the rendered source table against the author journal. The
    /// published pages can also serve a fresh view or one that missed a frame.
    pub(crate) fn capture_retained(
        frame: &myth_scene::SceneFrame<'_>,
        retained: &mut ExtractedScene,
        assets: &AssetServer,
        elapsed_seconds: f64,
        previous: Option<OwnedRenderSceneCursor>,
    ) -> Result<(Self, OwnedRenderSceneCursor), String> {
        let origin = frame.scene().origin_token();
        let previous = retained
            .retained_owned_capture
            .take()
            .filter(|(cursor, _)| {
                previous == Some(*cursor)
                    && retained.origin_token == Some(origin)
                    && cursor.frame.scene_id() == frame.id().scene_id()
            });
        let stats = retained.extract_published_inner(
            frame.scene(),
            &frame.mutations(),
            None,
            assets,
            elapsed_seconds,
            true,
        );
        if retained.render_world.has_unstable_authority() {
            return Err("material changed during scene extraction".into());
        }
        let sequence = NEXT_OWNED_RENDER_SCENE_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let updated = previous.and_then(|(base, rows)| {
            let delta = retained.render_world_delta(base.world);
            if delta.requires_full_rebuild {
                return None;
            }
            let (rows, same_assets) = rows.update(
                retained.render_items.authored(),
                delta.changes,
                delta.membership.map(Arc::as_ref),
            )?;
            let asset_shape = if same_assets {
                base.asset_shape()
            } else {
                sequence
            };
            let delta = OwnedRenderSceneDelta {
                base,
                changes: delta.changes.to_vec(),
                membership: delta.membership.cloned(),
            };
            Some((rows, Some(delta), asset_shape))
        });
        let (items, delta, asset_shape) = updated.unwrap_or_else(|| {
            (
                PublishedRows::capture(retained.render_items.authored()),
                None,
                sequence,
            )
        });
        let cursor = OwnedRenderSceneCursor {
            frame: frame.id(),
            sequence,
            world: retained.render_world.cursor(),
            asset_shape,
        };
        // This acknowledgement is local to the producer. Delivery and
        // successful GPU submission are independent on the consumer.
        let acknowledged = retained.acknowledge_render_world_delta(cursor.world);
        debug_assert!(acknowledged);
        retained.retained_owned_capture = Some((cursor, items.clone()));
        let publication = OwnedRenderScenePublication {
            source_index: Arc::clone(retained.render_world.source_index()),
            topology_epoch: frame.mutations().topology_epoch,
            shadow_bounds: retained.render_world.shadow_caster_bounds_union(),
            workload: retained.render_world.synopsis(),
            cursor,
            delta,
            rows: items,
        };
        let packet = Self::from_items(
            frame,
            publication,
            #[cfg(feature = "3dgs")]
            Arc::clone(retained.render_world.gaussian_instances()),
            stats,
        );
        Ok((packet, cursor))
    }

    fn from_items(
        frame: &myth_scene::SceneFrame<'_>,
        items: OwnedRenderScenePublication,
        #[cfg(feature = "3dgs")] gaussian_instances: Arc<Vec<ExtractedGaussianInstance>>,
        extraction_stats: RenderWorldSyncStats,
    ) -> Self {
        let scene = frame.scene();
        let mut lights = Vec::new();
        ExtractedScene::append_active_lights(scene, &mut lights, |_| true);
        Self {
            #[cfg(feature = "3dgs")]
            gaussian_instances,
            items: Arc::new(items),
            lights,
            background: scene.background.mode.clone(),
            environment: scene.environment.clone(),
            shader_defines: scene.shader_defines().clone(),
            origin: scene.origin_token(),
            extraction_stats,
        }
    }
}

/// Each view retains exactly the world it last submitted. Cancelled attempts and
/// skipped publications cannot advance the previous transforms used for motion.
#[derive(Default)]
struct OwnedWorldHistory {
    installed: Option<Arc<OwnedRenderScenePublication>>,
    submitted: Option<(myth_scene::OriginToken, Arc<OwnedRenderScenePublication>)>,
}

impl OwnedRenderScenePublication {
    /// Compare stable node identities against the last successful submission.
    fn update_view_motion(
        &self,
        submitted: Option<&Self>,
        delta: Option<&OwnedRenderSceneDelta>,
        motion: &mut FxHashMap<NodeHandle, Mat4>,
    ) -> usize {
        let Some(submitted) = submitted else {
            motion.clear();
            return 0;
        };
        let mut examined = 0;
        let mut compare = |index: usize, motion: &mut FxHashMap<NodeHandle, Mat4>| {
            examined += 1;
            let item = self.rows.get(index).expect("published source");
            let previous = submitted
                .source_index
                .get(&item.node_handle)
                .and_then(|source| submitted.rows.get(source.index()));
            if let Some(old) = previous
                && old.world_matrix != item.world_matrix
            {
                motion.insert(item.node_handle, old.world_matrix);
            } else {
                motion.remove(&item.node_handle);
            }
        };
        if let Some(delta) = delta {
            if let Some(layout) = &delta.membership {
                for &(_, node) in &layout.removed {
                    motion.remove(&node);
                }
                for source in &layout.added {
                    compare(source.index(), motion);
                }
            }
            for change in &delta.changes {
                if change.flags.contains(RenderWorldChangeFlags::TRANSFORM) {
                    compare(change.source.index(), motion);
                }
            }
        } else {
            motion.clear();
            for index in self.rows.different_rows(&submitted.rows) {
                compare(index, motion);
            }
        }
        examined
    }

    fn view_workload(&self, motion: &FxHashMap<NodeHandle, Mat4>) -> GpuDrivenWorkloadSynopsis {
        let mut workload = self.workload;
        workload.transform_changed_count = motion.len().try_into().unwrap_or(u32::MAX);
        for (node, previous) in motion {
            if !previous.is_finite() {
                let source = self.source_index[node];
                workload.exclude_invalid_previous(
                    self.rows.get(source.index()).expect("published source"),
                );
            }
        }
        workload
    }
}

#[derive(Debug, Clone, Copy, Default)]
struct RenderItemExtractionStatus {
    has_unresolved_assets: bool,
    has_unstable_authority: bool,
    items_examined: usize,
}

const SUBMITTED_HISTORY_EMPTY: u32 = 0;
const SUBMITTED_HISTORY_WRITING: u32 = 1;
const SUBMITTED_HISTORY_READY: u32 = 2;

/// Wasm-compatible single-slot publication for the post-submit history token.
/// The state word protects the split revision fields; AtomicU64 is avoided so
/// this remains available on wasm32 targets without native 64-bit atomics.
#[derive(Default)]
struct SubmittedWorldHistoryMarker {
    state: AtomicU32,
    scene_id: AtomicU32,
    revision_low: AtomicU32,
    revision_high: AtomicU32,
}

impl SubmittedWorldHistoryMarker {
    fn publish(&self, cursor: RenderWorldConsumerCursor) {
        loop {
            match self.state.load(Ordering::Acquire) {
                SUBMITTED_HISTORY_EMPTY => {
                    if self
                        .state
                        .compare_exchange(
                            SUBMITTED_HISTORY_EMPTY,
                            SUBMITTED_HISTORY_WRITING,
                            Ordering::Acquire,
                            Ordering::Relaxed,
                        )
                        .is_err()
                    {
                        continue;
                    }
                    self.store_token(cursor);
                    self.state.store(SUBMITTED_HISTORY_READY, Ordering::Release);
                    return;
                }
                SUBMITTED_HISTORY_READY => {
                    if self
                        .state
                        .compare_exchange(
                            SUBMITTED_HISTORY_READY,
                            SUBMITTED_HISTORY_WRITING,
                            Ordering::Acquire,
                            Ordering::Relaxed,
                        )
                        .is_err()
                    {
                        continue;
                    }
                    // Serial M7.9 drains before another frame can submit. If
                    // a future executor nevertheless publishes twice, retain
                    // the queue-latest token without a post-submit panic; the
                    // exact revision gate at drain either settles it or
                    // invalidates the derived authority fail-closed.
                    self.store_token(cursor);
                    self.state.store(SUBMITTED_HISTORY_READY, Ordering::Release);
                    return;
                }
                SUBMITTED_HISTORY_WRITING => std::hint::spin_loop(),
                _ => unreachable!("invalid submitted RenderWorld marker state"),
            }
        }
    }

    fn take(&self) -> Option<RenderWorldConsumerCursor> {
        loop {
            match self.state.load(Ordering::Acquire) {
                SUBMITTED_HISTORY_EMPTY => return None,
                SUBMITTED_HISTORY_READY => {
                    if self
                        .state
                        .compare_exchange(
                            SUBMITTED_HISTORY_READY,
                            SUBMITTED_HISTORY_WRITING,
                            Ordering::Acquire,
                            Ordering::Relaxed,
                        )
                        .is_err()
                    {
                        continue;
                    }
                    let cursor = self.load_token();
                    self.state.store(SUBMITTED_HISTORY_EMPTY, Ordering::Release);
                    return Some(cursor);
                }
                SUBMITTED_HISTORY_WRITING => std::hint::spin_loop(),
                _ => unreachable!("invalid submitted RenderWorld marker state"),
            }
        }
    }

    fn load_token(&self) -> RenderWorldConsumerCursor {
        let low = self.revision_low.load(Ordering::Relaxed);
        let high = self.revision_high.load(Ordering::Relaxed);
        RenderWorldConsumerCursor {
            scene_id: self.scene_id.load(Ordering::Relaxed),
            revision: u64::from(low) | (u64::from(high) << 32),
        }
    }

    fn store_token(&self, cursor: RenderWorldConsumerCursor) {
        self.scene_id.store(cursor.scene_id, Ordering::Relaxed);
        self.revision_low
            .store(cursor.revision as u32, Ordering::Relaxed);
        self.revision_high
            .store((cursor.revision >> 32) as u32, Ordering::Relaxed);
    }
}

const _: fn() = || {
    fn assert_sync<T: Sync>() {}
    assert_sync::<ExtractedScene>();
};

impl ExtractedScene {
    /// Creates an empty extracted scene
    #[must_use]
    pub fn new() -> Self {
        Self {
            render_items: RenderRows::default(),
            transparent_companions: Arc::default(),
            #[cfg(feature = "terrain")]
            terrain_item_start: None,
            #[cfg(feature = "terrain")]
            terrain_instances: Vec::new(),
            #[cfg(feature = "terrain")]
            terrain_caster_bounds: None,
            render_world: PersistentRenderWorld::new(),
            render_world_pending: FxHashMap::default(),
            render_branches: RenderBranches::default(),
            render_world_hierarchy_stack: Vec::new(),
            render_world_ordered_changes: Vec::new(),
            render_world_changed_sources: Vec::new(),
            render_world_inserted_items: Vec::new(),
            render_world_removed_indices: Vec::new(),
            origin_token: None,
            material_fact_scratch: MaterialFactScratch::default(),
            submitted_world_history: SubmittedWorldHistoryMarker::default(),
            owned_history: OwnedWorldHistory::default(),
            retained_owned_capture: None,
            render_world_scratch_underutilized_frames: 0,
            gpu_driven_facts_captured: false,
            gpu_driven_synopsis: GpuDrivenWorkloadSynopsis::default(),
            scene_id: 0,
            scene_variants: SceneFeatures::empty(),
            scene_defines: ShaderDefines::new(),
            background: BackgroundMode::default(),
            envvironment: Environment::default(),
            has_transmission: false,
            lights: Vec::new(),
            local_light_count: 0,
            directional_light_storage_buffer: CpuBuffer::new(
                vec![GpuLightStorage::default()],
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                Some("ExtractedSceneDirectionalLightStorageBuffer"),
            ),
            local_light_storage_buffer: CpuBuffer::new(
                vec![GpuLightStorage::default()],
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                Some("ExtractedSceneLocalLightStorageBuffer"),
            ),
            local_light_metadata_buffer: CpuBuffer::new(
                LightBufferMetadata::default(),
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                Some("ExtractedSceneLocalLightMetadata"),
            ),
            environment_uniforms_buffer: CpuBuffer::new(
                EnvironmentUniforms::default(),
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                Some("ExtractedSceneEnvironmentUniforms"),
            ),

            local_light_upload_cache: Vec::with_capacity(16),
            directional_light_upload_cache: Vec::with_capacity(4),
        }
    }

    /// Pre-allocates capacity
    #[must_use]
    pub fn with_capacity(item_capacity: usize) -> Self {
        Self {
            render_items: Vec::with_capacity(item_capacity).into(),
            transparent_companions: Arc::default(),
            #[cfg(feature = "terrain")]
            terrain_item_start: None,
            #[cfg(feature = "terrain")]
            terrain_instances: Vec::new(),
            #[cfg(feature = "terrain")]
            terrain_caster_bounds: None,
            render_world: PersistentRenderWorld::new(),
            render_world_pending: FxHashMap::default(),
            render_branches: RenderBranches::default(),
            render_world_hierarchy_stack: Vec::new(),
            render_world_ordered_changes: Vec::new(),
            render_world_changed_sources: Vec::new(),
            render_world_inserted_items: Vec::new(),
            render_world_removed_indices: Vec::new(),
            origin_token: None,
            material_fact_scratch: MaterialFactScratch::default(),
            submitted_world_history: SubmittedWorldHistoryMarker::default(),
            owned_history: OwnedWorldHistory::default(),
            retained_owned_capture: None,
            render_world_scratch_underutilized_frames: 0,
            gpu_driven_facts_captured: false,
            gpu_driven_synopsis: GpuDrivenWorkloadSynopsis::default(),
            scene_id: 0,
            scene_variants: SceneFeatures::empty(),
            scene_defines: ShaderDefines::new(),
            background: BackgroundMode::default(),
            envvironment: Environment::default(),
            has_transmission: false,
            lights: Vec::with_capacity(16),
            local_light_count: 0,
            directional_light_storage_buffer: CpuBuffer::new(
                vec![GpuLightStorage::default(); 4],
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                Some("ExtractedSceneDirectionalLightStorageBuffer"),
            ),
            local_light_storage_buffer: CpuBuffer::new(
                vec![GpuLightStorage::default(); 16],
                wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                Some("ExtractedSceneLocalLightStorageBuffer"),
            ),
            local_light_metadata_buffer: CpuBuffer::new(
                LightBufferMetadata::default(),
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                Some("ExtractedSceneLocalLightMetadata"),
            ),
            environment_uniforms_buffer: CpuBuffer::new(
                EnvironmentUniforms::default(),
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                Some("ExtractedSceneEnvironmentUniforms"),
            ),

            local_light_upload_cache: Vec::with_capacity(16),
            directional_light_upload_cache: Vec::with_capacity(4),
        }
    }

    /// Clear data for reuse
    pub fn clear(&mut self) {
        // `render_items` is the persistent render-world payload. Its length
        // and bytes remain untouched on a static warm frame.
        self.transparent_companions = Arc::default();
        self.gpu_driven_facts_captured = false;
        self.gpu_driven_synopsis = GpuDrivenWorkloadSynopsis::default();
        self.scene_defines.clear();
        self.scene_id = 0;
        self.lights.clear();
        self.local_light_count = 0;
    }

    #[must_use]
    pub fn local_light_count(&self) -> usize {
        self.local_light_count
    }

    #[must_use]
    pub fn directional_light_count(&self) -> usize {
        self.lights.len().saturating_sub(self.local_light_count)
    }

    #[must_use]
    pub fn local_lights(&self) -> &[ExtractedLight] {
        &self.lights[..self.local_light_count]
    }

    #[must_use]
    pub fn directional_lights(&self) -> &[ExtractedLight] {
        &self.lights[self.local_light_count..]
    }

    /// Reuse current instance memory, extract data from Scene.
    ///
    /// Extracts ALL active meshes into `render_items` without frustum culling.
    /// Frustum culling is deferred to the Cull phase where each `RenderView`
    /// independently culls from this unified list.
    #[cfg(any(test, feature = "rdg_bench_support"))]
    pub(crate) fn extract_into(
        &mut self,
        scene: &mut Scene,
        camera: &RenderCamera,
        assets: &AssetServer,
        elapsed_seconds: f64,
        max_light_count: usize,
        capture_gpu_driven_facts: bool,
    ) -> RenderWorldSyncStats {
        // Extraction is the final authority boundary for derived matrices.
        // Direct Renderer users are not required to remember a separate Scene
        // update call; the warm path is O(1), while a late mutation updates
        // only its retained dirty subtrees. Do not settle Scene's legacy
        // previous matrices here -- RenderWorld owns submitted-frame history.
        scene.flush_dirty_world_matrices();
        let batch = scene.render_mutations();
        let cursor = batch.cursor;
        let stats = self.extract_published(
            scene,
            &batch,
            camera,
            assets,
            elapsed_seconds,
            max_light_count,
            capture_gpu_driven_facts,
        );
        if !scene.acknowledge_render_mutations(cursor) {
            self.render_world.invalidate_scene_authority();
        }
        stats
    }

    /// Prepare a view from a published, immutable scene. Publication owns CPU
    /// journal acknowledgement; no render view can consume another's input.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn extract_published(
        &mut self,
        scene: &Scene,
        mutation_batch: &myth_scene::SceneMutationBatch<'_>,
        camera: &RenderCamera,
        assets: &AssetServer,
        elapsed_seconds: f64,
        max_light_count: usize,
        capture_gpu_driven_facts: bool,
    ) -> RenderWorldSyncStats {
        self.extract_published_inner(
            scene,
            mutation_batch,
            Some((camera, max_light_count)),
            assets,
            elapsed_seconds,
            capture_gpu_driven_facts,
        )
    }

    fn extract_published_inner(
        &mut self,
        scene: &Scene,
        mutation_batch: &myth_scene::SceneMutationBatch<'_>,
        view: Option<(&RenderCamera, usize)>,
        assets: &AssetServer,
        elapsed_seconds: f64,
        capture_gpu_driven_facts: bool,
    ) -> RenderWorldSyncStats {
        // Runtime terrain records belong to one renderer attempt. Strip them
        // before committing or reusing the author Scene's retained node table.
        #[cfg(feature = "terrain")]
        if let Some(start) = self.terrain_item_start.take() {
            self.render_items.truncate_suffix(start);
            self.terrain_instances.clear();
            self.terrain_caster_bounds = None;
        }
        // Queue submission is marked through a shared reference because the
        // graph arena still owns immutable snapshot borrows. Materialize that
        // result only now, after the previous graph/arena has been cleared and
        // before another Scene domain can become active.
        let submitted_history_settled = self.commit_marked_submitted_world_history().unwrap_or(0);
        self.owned_history = OwnedWorldHistory::default();
        self.retained_owned_capture = None;
        self.clear();
        self.gpu_driven_facts_captured = capture_gpu_driven_facts;
        #[cfg(feature = "rdg_bench_support")]
        let mut preparation = super::core::RdgExtractPreparation::default();
        #[cfg(feature = "rdg_bench_support")]
        let detail_started = web_time::Instant::now();
        if let Some((camera, max_light_count)) = view {
            self.extract_lights(scene, camera, max_light_count);
        }
        #[cfg(feature = "rdg_bench_support")]
        {
            preparation.child_ns[0] = detail_started.elapsed().as_nanos() as u64;
        }

        let scene_id = mutation_batch.scene_id;
        let topology_epoch = mutation_batch.topology_epoch;
        self.render_world
            .activate_scene(scene_id, &mut self.render_items, elapsed_seconds);
        if self.render_world.take_active_trim_signal() {
            self.trim_render_world_scratch();
        }
        self.render_world_pending.clear();
        self.render_world_hierarchy_stack.clear();
        self.render_world_ordered_changes.clear();
        self.render_world_changed_sources.clear();
        self.render_world_inserted_items.clear();
        self.render_world_removed_indices.clear();
        #[cfg(feature = "rdg_bench_support")]
        let detail_started = web_time::Instant::now();
        self.render_world.validate_asset_authority(
            assets,
            capture_gpu_driven_facts,
            #[cfg(feature = "rdg_bench_support")]
            &mut preparation,
        );
        #[cfg(feature = "rdg_bench_support")]
        {
            preparation.child_ns[1] = detail_started.elapsed().as_nanos() as u64;
        }
        let retained_gpu_facts_complete = self.render_world.gpu_facts_complete();
        let geometry_asset_epoch = assets.geometries.global_version();
        let material_asset_epoch = assets.materials.global_version();
        // The retained owned producer can acknowledge a fully tracked
        // hierarchy edit without re-extracting unrelated dense rows.
        let reconcile_tracked_topology = view.is_none() && refresh_membership_incrementally();
        let render_world_plan = self.render_world.begin_sync(
            mutation_batch,
            capture_gpu_driven_facts,
            geometry_asset_epoch,
            material_asset_epoch,
            reconcile_tracked_topology,
        );

        match render_world_plan {
            RenderWorldSyncPlan::FullRebuild(reason) => {
                self.render_branches.invalidate();
                self.clear_rows_for_rebuild(
                    scene,
                    view.is_some() && self.render_world.owns_scene(scene_id),
                );
                let previous_sources = self.render_world.source_index();
                let known_node_upper_bound = previous_sources
                    .len()
                    .saturating_add(mutation_batch.entries.len());
                let can_limit_to_known_nodes = reason == RenderWorldFullRebuildReason::TopologyChanged
                    && refresh_membership_incrementally()
                    && self.render_world.has_complete_mesh_membership()
                    // Indexed candidates need extra key lookups. Use the
                    // direct traversal when it would visit a similar count.
                    && known_node_upper_bound.saturating_mul(2) <= scene.meshes.len()
                    && mutation_batch.entries.iter().any(|entry| {
                        entry.flags.intersects(
                            myth_scene::SceneMutationFlags::TOPOLOGY
                                | myth_scene::SceneMutationFlags::ADDED
                                | myth_scene::SceneMutationFlags::REMOVED,
                        )
                    });
                let extraction = if can_limit_to_known_nodes {
                    // A TopologyChanged plan has complete Scene journal coverage.
                    // An unlisted mesh was previously hidden and must have a
                    // journal entry to become visible. Re-extract all previous
                    // sources as well, including the ones with no own entry:
                    // topology can change their world transforms and skin bounds.
                    let nodes = previous_sources.keys().copied().chain(
                        mutation_batch
                            .entries
                            .iter()
                            .map(|entry| entry.node)
                            .filter(|node| !previous_sources.contains_key(node)),
                    );
                    Self::extract_render_item_candidates(
                        self.render_items.authored_mut(),
                        &mut self.material_fact_scratch,
                        capture_gpu_driven_facts,
                        scene,
                        assets,
                        nodes.map(|node| (node, scene.meshes.get(node))),
                    )
                } else {
                    Self::extract_render_items(
                        self.render_items.authored_mut(),
                        &mut self.material_fact_scratch,
                        capture_gpu_driven_facts,
                        scene,
                        assets,
                    )
                };
                self.render_items
                    .authored_mut()
                    .sort_unstable_by_key(|item| node_order(item.node_handle));
                #[cfg(feature = "3dgs")]
                self.render_world.rebuild_gaussian_instances(scene, assets);
                self.render_world.commit_full_rebuild(
                    &self.render_items,
                    scene_id,
                    topology_epoch,
                    capture_gpu_driven_facts,
                    geometry_asset_epoch,
                    material_asset_epoch,
                    extraction.has_unresolved_assets,
                    extraction.has_unstable_authority,
                    extraction.items_examined,
                );
            }
            RenderWorldSyncPlan::UpdateTransforms => {
                #[cfg(feature = "rdg_bench_support")]
                let detail_started = web_time::Instant::now();
                #[cfg(feature = "rdg_bench_support")]
                {
                    preparation.mutation_entries = self.render_world.mutations().len() as u64;
                }
                self.material_fact_scratch.begin();
                let refresh_materials = self.render_world.has_material_refreshes();
                if refresh_materials {
                    // Asset edits do not pass through the Scene journal.
                    // Find every retained user before publishing new authority.
                    for item in self.render_items.iter() {
                        if self.render_world.should_refresh_material(item.material) {
                            *self
                                .render_world_pending
                                .entry(item.node_handle)
                                .or_default() |= myth_scene::SceneMutationFlags::RENDERABLE;
                        }
                    }
                }
                let mut has_transform_mutations = false;
                let prune = self.render_branches.prepare(scene, mutation_batch);
                for &mutation in self.render_world.mutations() {
                    let mut flags = mutation.flags;
                    if prune
                        && flags == myth_scene::SceneMutationFlags::TRANSFORM
                        && !self.render_branches.contains(mutation.node)
                    {
                        continue;
                    }
                    if reconcile_tracked_topology
                        && flags.intersects(
                            myth_scene::SceneMutationFlags::TOPOLOGY
                                | myth_scene::SceneMutationFlags::ADDED
                                | myth_scene::SceneMutationFlags::REMOVED,
                        )
                    {
                        // A topology edit can move descendants or change
                        // sibling skins that depended on a removed bone.
                        flags |= myth_scene::SceneMutationFlags::TRANSFORM;
                    }
                    has_transform_mutations |=
                        flags.contains(myth_scene::SceneMutationFlags::TRANSFORM);
                    let entry = self.render_world_pending.entry(mutation.node).or_default();
                    let propagate_transform = flags
                        .contains(myth_scene::SceneMutationFlags::TRANSFORM)
                        && !entry.contains(myth_scene::SceneMutationFlags::TRANSFORM);
                    *entry |= flags;
                    if propagate_transform {
                        self.render_world_hierarchy_stack.push(mutation.node);
                    }
                    while let Some(parent) = self.render_world_hierarchy_stack.pop() {
                        let Some(parent_node) = scene.nodes.get(parent) else {
                            continue;
                        };
                        for &child in parent_node.children() {
                            #[cfg(feature = "rdg_bench_support")]
                            {
                                preparation.propagated_children += 1;
                            }
                            if prune && !self.render_branches.contains(child) {
                                continue;
                            }
                            let child_flags = self.render_world_pending.entry(child).or_default();
                            if !child_flags.contains(myth_scene::SceneMutationFlags::TRANSFORM) {
                                *child_flags |= myth_scene::SceneMutationFlags::TRANSFORM;
                                self.render_world_hierarchy_stack.push(child);
                            }
                        }
                    }
                }
                // Descendant propagation cannot introduce TRANSFORM without a
                // source transform mutation in this transaction.
                if has_transform_mutations {
                    // A skin's culling bounds live in its root-bone space. That
                    // bone can be a sibling of the mesh, so hierarchy propagation
                    // alone cannot invalidate the mesh's retained world bounds.
                    #[cfg(feature = "rdg_bench_support")]
                    let skin_scan_started = (!scene.skins.is_empty()).then(web_time::Instant::now);
                    if let Some(dependencies) = scene.skin_bounds_dependencies() {
                        for (root, meshes) in dependencies {
                            if self.render_world_pending.get(&root).is_some_and(|flags| {
                                flags.contains(myth_scene::SceneMutationFlags::TRANSFORM)
                            }) {
                                #[cfg(feature = "rdg_bench_support")]
                                {
                                    preparation.skin_bindings_scanned += meshes.len() as u64;
                                    preparation.skin_bounds_roots_changed += meshes.len() as u64;
                                }
                                for &mesh in meshes {
                                    *self.render_world_pending.entry(mesh).or_default() |=
                                        myth_scene::SceneMutationFlags::TRANSFORM;
                                }
                            }
                        }
                    } else {
                        for (mesh_node, binding) in &scene.skins {
                            #[cfg(feature = "rdg_bench_support")]
                            {
                                preparation.skin_bindings_scanned += 1;
                            }
                            let root = scene
                                .skeleton_pool
                                .get(binding.skeleton)
                                .and_then(myth_scene::Skeleton::root_bone);
                            if root.is_some_and(|root| {
                                self.render_world_pending.get(&root).is_some_and(|flags| {
                                    flags.contains(myth_scene::SceneMutationFlags::TRANSFORM)
                                })
                            }) {
                                #[cfg(feature = "rdg_bench_support")]
                                {
                                    preparation.skin_bounds_roots_changed += 1;
                                }
                                *self.render_world_pending.entry(mesh_node).or_default() |=
                                    myth_scene::SceneMutationFlags::TRANSFORM;
                            }
                        }
                    }
                    #[cfg(feature = "rdg_bench_support")]
                    if let Some(started) = skin_scan_started {
                        preparation.skin_bounds_dependency_scan_ns =
                            started.elapsed().as_nanos() as u64;
                    }
                }
                // Ancestors and bone roots still participate in propagation above.
                // Only nodes with current or retained render inputs need sorting.
                #[cfg(feature = "3dgs")]
                let update_gaussians = !scene.gaussian_instances.is_empty()
                    || !self.render_world.gaussian_instances().is_empty();
                #[cfg(not(feature = "3dgs"))]
                let update_gaussians = false;
                self.render_world_ordered_changes.extend(
                    self.render_world_pending
                        .iter()
                        .filter(|&(&node, _)| {
                            update_gaussians
                                || scene.meshes.contains_key(node)
                                || self.render_world.source_for_node(node).is_some()
                        })
                        .map(|(&node, &flags)| (node, flags)),
                );
                self.render_world_ordered_changes
                    .sort_unstable_by_key(|(node, _)| node_order(*node));
                #[cfg(feature = "rdg_bench_support")]
                {
                    preparation.ordered_candidates = self.render_world_ordered_changes.len() as u64;
                    preparation.child_ns[2] = detail_started.elapsed().as_nanos() as u64;
                }

                #[cfg(feature = "rdg_bench_support")]
                let detail_started = web_time::Instant::now();
                let mut structural_fallback = false;
                let refresh_membership = refresh_membership_incrementally();
                let geo_guard = assets.geometries.read_lock();
                let mat_guard = assets.materials.read_lock();
                for &(node_handle, flags) in &self.render_world_ordered_changes {
                    let source = self.render_world.source_for_node(node_handle);
                    let node = scene.nodes.get(node_handle);
                    let mesh = scene.meshes.get(node_handle);

                    let Some(source) = source else {
                        #[cfg(feature = "rdg_bench_support")]
                        {
                            preparation.refresh_sources_missing += 1;
                        }
                        if let (Some(node), Some(mesh)) = (node, mesh)
                            && node.visible
                            && mesh.visible
                        {
                            if let Some(geometry) = geo_guard.get_loaded(mesh.geometry)
                                && let Some(material) = mat_guard.get_loaded(mesh.material)
                            {
                                if refresh_membership
                                    && !structural_fallback
                                    && let Some(material_facts) = self
                                        .material_fact_scratch
                                        .capture(mesh.material, material, capture_gpu_driven_facts)
                                    && let Some(item) = extract_render_item(
                                        scene,
                                        node_handle,
                                        node,
                                        mesh,
                                        geometry,
                                        material,
                                        material_facts,
                                        capture_gpu_driven_facts,
                                        None,
                                    )
                                {
                                    self.render_world_inserted_items.push(item);
                                } else {
                                    structural_fallback = true;
                                }
                            } else {
                                // The Scene mutation can still be acknowledged:
                                // this retained latch makes the next asset epoch
                                // advance a mandatory full rebuild, so an
                                // unavailable source can never be forgotten.
                                self.render_world.note_unresolved_assets();
                            }
                        }
                        continue;
                    };
                    #[cfg(feature = "rdg_bench_support")]
                    {
                        preparation.refresh_sources_found += 1;
                    }
                    let Some(item) = self
                        .render_items
                        .get_mut(source.index())
                        .filter(|item| item.node_handle == node_handle)
                    else {
                        structural_fallback = true;
                        continue;
                    };
                    let (Some(node), Some(mesh)) = (node, mesh) else {
                        if reconcile_tracked_topology
                            && flags.contains(myth_scene::SceneMutationFlags::REMOVED)
                        {
                            self.render_world_removed_indices.push(source.index());
                        } else {
                            structural_fallback = true;
                        }
                        continue;
                    };
                    let Some(geometry) = geo_guard.get_loaded(mesh.geometry) else {
                        structural_fallback = true;
                        continue;
                    };
                    let Some(material) = mat_guard.get_loaded(mesh.material) else {
                        structural_fallback = true;
                        continue;
                    };
                    let Some(material_facts) = self.material_fact_scratch.capture(
                        mesh.material,
                        material,
                        capture_gpu_driven_facts,
                    ) else {
                        structural_fallback = true;
                        continue;
                    };
                    // Both paths use the same coherent material capture. In particular, a
                    // writer cannot make two users of one material choose different facts.
                    let pose_update = (flags == myth_scene::SceneMutationFlags::TRANSFORM
                        && node.visible
                        && mesh.visible
                        && item.geometry == mesh.geometry
                        && item.geometry_asset_version == geometry.version
                        && item.geometry_asset_identity == geometry.identity
                        && item.material == mesh.material
                        && item.material_asset_version == material.version
                        && item.material_asset_identity == material.identity
                        && item.material_version == material_facts.material_version
                        && item.material_classification == material_facts.classification
                        && item.cast_shadows
                            == (mesh.cast_shadows && material_facts.casts_shadows)
                        && (!capture_gpu_driven_facts
                            || item.material_gpu_scene_compatible
                                == material_facts.gpu_scene_compatible)
                        && (!refresh_materials
                            || self
                                .render_world
                                .matches_material_authority(item, capture_gpu_driven_facts)))
                    .then(|| extract_render_item_pose(scene, node_handle, node, geometry))
                    .filter(|pose| pose.skeleton == item.skeleton);
                    let previous_world = item.world_matrix;
                    let previous_aabb = item.world_aabb;
                    let previous_geometry = item.geometry;
                    let previous_material = item.material;
                    let mut change_flags = RenderWorldChangeFlags::empty();
                    let gpu_facts_valid = if let Some(pose) = pose_update {
                        if item.item_variant_flags != pose.item_variant_flags {
                            change_flags.insert(RenderWorldChangeFlags::FIXED_STATE);
                        }
                        item.world_matrix = pose.world_matrix;
                        item.world_aabb = pose.world_aabb;
                        item.item_variant_flags = pose.item_variant_flags;
                        retained_gpu_facts_complete
                    } else {
                        let Some(mut next_item) = extract_render_item(
                            scene,
                            node_handle,
                            node,
                            mesh,
                            geometry,
                            material,
                            material_facts,
                            capture_gpu_driven_facts,
                            item.morph.as_ref(),
                        ) else {
                            if refresh_membership {
                                self.render_world_removed_indices.push(source.index());
                            } else {
                                structural_fallback = true;
                            }
                            continue;
                        };
                        let gpu_facts_valid = capture_gpu_driven_facts
                            || (retained_gpu_facts_complete
                                && preserve_gpu_facts(item, &mut next_item));
                        if refresh_materials
                            && !self
                                .render_world
                                .matches_material_authority(&next_item, capture_gpu_driven_facts)
                        {
                            structural_fallback = true;
                            continue;
                        }
                        let morph_changed = match (&item.morph, &next_item.morph) {
                            (Some(a), Some(b)) => !Arc::ptr_eq(a, b),
                            (None, None) => false,
                            _ => true,
                        };
                        if morph_changed {
                            change_flags.insert(RenderWorldChangeFlags::MORPH);
                        }
                        if !render_item_fixed_state_eq(item, &next_item) {
                            change_flags.insert(RenderWorldChangeFlags::FIXED_STATE);
                        }
                        *item = next_item;
                        gpu_facts_valid
                    };
                    if previous_world != item.world_matrix
                        || previous_aabb.min != item.world_aabb.min
                        || previous_aabb.max != item.world_aabb.max
                    {
                        change_flags.insert(RenderWorldChangeFlags::TRANSFORM);
                    }
                    if view.is_some() {
                        self.render_world.track_transform(
                            node_handle,
                            previous_world,
                            item.world_matrix,
                        );
                    }
                    if !change_flags.is_empty() {
                        self.render_world_changed_sources
                            .push(RenderWorldSourceUpdate {
                                node: node_handle,
                                flags: change_flags,
                                previous_geometry,
                                previous_material,
                                gpu_facts_valid,
                            });
                    }
                }
                let membership_changed = !self.render_world_inserted_items.is_empty()
                    || !self.render_world_removed_indices.is_empty();
                // A profile transition changes the authority of all GPU-only facts.
                // Re-extract once across this boundary rather than mixing profiles.
                structural_fallback |= membership_changed
                    && self.render_world.gpu_facts_complete() != capture_gpu_driven_facts;
                if (membership_changed || refresh_materials) && !structural_fallback {
                    // A publication can race validation without changing the
                    // storage epoch. Verify refreshed users against the same
                    // material authority before committing any changed rows.
                    let updated_items = self
                        .render_world_changed_sources
                        .iter()
                        .filter(|_| !refresh_materials)
                        .filter_map(|update| {
                            let source = self.render_world.source_for_node(update.node)?;
                            self.render_items.get(source.index())
                        });
                    structural_fallback = geometry_asset_epoch
                        != assets.geometries.global_version()
                        || material_asset_epoch != assets.materials.global_version()
                        || self
                            .render_world_inserted_items
                            .iter()
                            .chain(updated_items)
                            .any(|item| {
                                !self
                                    .render_world
                                    .matches_material_authority(item, capture_gpu_driven_facts)
                            });
                }
                drop(geo_guard);
                drop(mat_guard);
                #[cfg(feature = "rdg_bench_support")]
                {
                    preparation.child_ns[3] = detail_started.elapsed().as_nanos() as u64;
                }

                if structural_fallback {
                    self.clear_rows_for_rebuild(scene, view.is_some());
                    let extraction = Self::extract_render_items(
                        self.render_items.authored_mut(),
                        &mut self.material_fact_scratch,
                        capture_gpu_driven_facts,
                        scene,
                        assets,
                    );
                    self.render_items
                        .authored_mut()
                        .sort_unstable_by_key(|item| node_order(item.node_handle));
                    #[cfg(feature = "3dgs")]
                    self.render_world.rebuild_gaussian_instances(scene, assets);
                    self.render_world
                        .note_full_rebuild_reason(RenderWorldFullRebuildReason::TopologyChanged);
                    self.render_world.commit_full_rebuild(
                        &self.render_items,
                        scene_id,
                        topology_epoch,
                        capture_gpu_driven_facts,
                        geometry_asset_epoch,
                        material_asset_epoch,
                        extraction.has_unresolved_assets,
                        extraction.has_unstable_authority,
                        extraction
                            .items_examined
                            .saturating_add(self.render_world_ordered_changes.len()),
                    );
                    // The conservative rebuild has already completed this
                    // branch's transaction.
                    self.gpu_driven_synopsis = self.render_world.synopsis();
                } else if membership_changed {
                    #[cfg(feature = "3dgs")]
                    self.render_world.update_gaussian_instances(
                        scene,
                        assets,
                        &self.render_world_ordered_changes,
                    );
                    self.render_world.commit_membership(
                        &mut self.render_items,
                        &mut self.render_world_inserted_items,
                        &mut self.render_world_removed_indices,
                        &self.render_world_changed_sources,
                        self.render_world_ordered_changes.len(),
                        capture_gpu_driven_facts,
                    );
                } else {
                    #[cfg(feature = "3dgs")]
                    self.render_world.update_gaussian_instances(
                        scene,
                        assets,
                        &self.render_world_ordered_changes,
                    );
                    self.render_world.commit_transform_updates(
                        &self.render_items,
                        &self.render_world_changed_sources,
                        self.render_world_ordered_changes.len(),
                        capture_gpu_driven_facts,
                    );
                }
            }
            RenderWorldSyncPlan::Reuse => {
                self.material_fact_scratch.begin();
                self.render_world.commit_reuse(&self.render_items);
            }
        }
        // Seed the retained authority from the coherent reads already made for
        // new and changed rows. A later write will arrive through the asset store.
        for handle in &self.material_fact_scratch.touched {
            let facts = self.material_fact_scratch.captures[handle];
            if facts.available {
                self.render_world.note_material_revision(
                    *handle,
                    facts.publication_revision,
                    capture_gpu_driven_facts,
                );
            }
        }
        let origin_token = scene.origin_token();
        if self
            .origin_token
            .is_some_and(|previous| previous != origin_token)
        {
            self.render_world
                .reset_coordinate_history(&self.render_items);
        }
        self.origin_token = Some(origin_token);
        self.gpu_driven_synopsis = if capture_gpu_driven_facts {
            self.render_world.synopsis()
        } else {
            GpuDrivenWorkloadSynopsis::default()
        };
        #[cfg(feature = "rdg_bench_support")]
        let detail_started = web_time::Instant::now();
        if view.is_some() {
            self.extract_environment(scene);
        }
        #[cfg(feature = "rdg_bench_support")]
        {
            preparation.child_ns[4] = detail_started.elapsed().as_nanos() as u64;
        }
        self.maybe_trim_render_world_scratch();
        if let Some((camera, _)) = view {
            self.apply_view_variants(camera);
        }

        let mut stats = self.render_world.last_stats();
        #[cfg(feature = "rdg_bench_support")]
        {
            preparation.unique_material_facts = self.material_fact_scratch.touched.len() as u64;
            stats.preparation = preparation;
        }
        stats.submitted_history_settled =
            u32::try_from(submitted_history_settled).unwrap_or(u32::MAX);
        stats.retained_bytes = stats
            .retained_bytes
            .saturating_add(self.render_world_pending.capacity().saturating_mul(
                std::mem::size_of::<NodeHandle>()
                    + std::mem::size_of::<myth_scene::SceneMutationFlags>(),
            ))
            .saturating_add(
                self.render_world_hierarchy_stack
                    .capacity()
                    .saturating_mul(std::mem::size_of::<NodeHandle>()),
            )
            .saturating_add(self.render_world_ordered_changes.capacity().saturating_mul(
                std::mem::size_of::<(NodeHandle, myth_scene::SceneMutationFlags)>(),
            ))
            .saturating_add(
                self.render_world_changed_sources
                    .capacity()
                    .saturating_mul(std::mem::size_of::<RenderWorldSourceUpdate>()),
            )
            .saturating_add(self.material_fact_scratch.retained_bytes())
            .saturating_add(self.render_branches.retained_bytes());
        stats
    }

    fn apply_view_variants(&mut self, camera: &RenderCamera) {
        #[cfg(not(feature = "debug_view"))]
        let _ = camera;
        self.scene_variants.clear();
        self.add_shadow_variant();

        if matches!(self.background, BackgroundMode::Procedural(_)) {
            self.scene_defines.set("USE_ATMOSPHERE_TRANSMITTANCE", "1");
        }

        // Material-override debug view — inject shader defines so the PBR
        // fragment shader short-circuits lighting and outputs raw attributes.
        #[cfg(feature = "debug_view")]
        {
            use myth_scene::camera::DebugViewMode;
            match camera.debug_view.mode {
                DebugViewMode::Albedo => self.scene_defines.set("DEBUG_VIEW_ALBEDO", "1"),
                DebugViewMode::Roughness => self.scene_defines.set("DEBUG_VIEW_ROUGHNESS", "1"),
                DebugViewMode::Metalness => self.scene_defines.set("DEBUG_VIEW_METALNESS", "1"),
                _ => {}
            }
        }
    }

    pub(crate) fn set_post_process_variants(
        &mut self,
        settings: &crate::scene_input::ScenePassSettings,
    ) {
        for (feature, name, enabled) in [
            (SceneFeatures::USE_SSAO, "USE_SSAO", settings.ssao.is_some()),
            (SceneFeatures::USE_SSS, "USE_SSS", settings.ssss.is_some()),
            (SceneFeatures::USE_SSGI, "USE_SSGI", settings.ssgi.is_some()),
            (SceneFeatures::USE_SSR, "USE_SSR", settings.ssr.is_some()),
        ] {
            self.scene_variants.set(feature, enabled);
            if enabled {
                self.scene_defines.set(name, "1");
            } else {
                self.scene_defines.remove(name);
            }
        }
        if self
            .scene_variants
            .intersects(SceneFeatures::USE_SCREEN_SPACE_FEATURES)
        {
            self.scene_defines.set("USE_SCREEN_SPACE_FEATURES", "1");
        } else {
            self.scene_defines.remove("USE_SCREEN_SPACE_FEATURES");
        }
    }

    /// Refresh the extracted scene's GPU-facing light and environment buffers.
    pub fn prepare_gpu_scene_inputs(&mut self, env_map_max_mip_level: f32) {
        self.sync_directional_light_storage_buffer();
        self.sync_local_light_storage_buffer();
        self.sync_local_light_metadata_buffer();
        self.sync_environment_uniforms(env_map_max_mip_level);
    }

    fn extract_lights(&mut self, scene: &Scene, camera: &RenderCamera, max_light_count: usize) {
        Self::append_active_lights(scene, &mut self.lights, |light| {
            light_is_visible_for_camera(light, camera)
        });
        self.sort_lights(camera, max_light_count);
    }

    fn append_active_lights(
        scene: &Scene,
        lights: &mut Vec<ExtractedLight>,
        mut include: impl FnMut(&ExtractedLight) -> bool,
    ) {
        lights.reserve(scene.lights.len());
        for (light, world_matrix) in scene.iter_active_lights() {
            let position = world_matrix.translation.to_vec3();
            let mut direction = world_matrix
                .transform_vector3(-glam::Vec3::Z)
                .normalize_or_zero();

            let mut area_half_width = Vec3::ZERO;
            let mut area_half_height = Vec3::ZERO;
            if let LightKind::RectArea(area) = &light.kind {
                if !area.is_valid()
                    || !position.is_finite()
                    || !light.color.is_finite()
                    || !light.intensity.is_finite()
                    || light.intensity <= 0.0
                    || !(light.color * light.intensity).is_finite()
                {
                    continue;
                }
                area_half_width = world_matrix.transform_vector3(Vec3::X) * (area.width * 0.5);
                area_half_height = world_matrix.transform_vector3(Vec3::Y) * (area.height * 0.5);
                if !area_half_width.is_finite() || !area_half_height.is_finite() {
                    continue;
                }
                let normal = area_half_width.cross(area_half_height);
                let area_squared = normal.length_squared();
                let axis_product =
                    area_half_width.length_squared() * area_half_height.length_squared();
                let range_squared = area.range * area.range;
                // Match both GPU consumers: reject nearly collinear panels
                // before their Gram inverse becomes numerically unstable.
                if !axis_product.is_finite()
                    || !area_squared.is_finite()
                    || area_squared <= (axis_product * 1e-8).max(1e-20)
                    || !range_squared.is_finite()
                    || range_squared <= 0.0
                {
                    continue;
                }
                // Mirrored winding deliberately flips a single-sided emitter.
                direction = -normal / area_squared.sqrt();
                let radius =
                    rect_area_influence_radius(area_half_width, area_half_height, area.range);
                if !radius.is_finite() {
                    continue;
                }
            }

            let extracted_light = ExtractedLight {
                id: light.id(),
                color: light.color,
                intensity: light.intensity,
                distance_decay: light.distance_decay(),
                flags: light.flags,
                cast_shadows: light.cast_shadows,
                kind: light.kind.clone(),
                position,
                direction,
                area_half_width,
                area_half_height,
                shadow: light.shadow.as_ref().map(ShadowConfig::sanitized),
            };
            if include(&extracted_light) {
                lights.push(extracted_light);
            }
        }
    }

    fn sort_lights(&mut self, camera: &RenderCamera, max_light_count: usize) {
        let visible_light_count = self.lights.len();
        let camera_position = camera.position.to_array().into();
        let (local_light_count, truncated_count) =
            sort_and_truncate_lights(&mut self.lights, camera_position, max_light_count);
        if truncated_count > 0 {
            log::warn!(
                "Extracted light list truncated from {} to {} entries to satisfy GPU storage buffer limits",
                visible_light_count,
                self.lights.len(),
            );
        }

        self.local_light_count = local_light_count;
    }

    fn add_shadow_variant(&mut self) {
        if self.lights.iter().any(|light| light.cast_shadows) {
            self.scene_defines.set("HAS_SHADOWS", "1");
            self.scene_variants.insert(SceneFeatures::HAS_SHADOWS);
        }
    }

    pub(crate) fn reset_owned_history(&mut self) {
        self.submitted_world_history.take();
        self.owned_history = OwnedWorldHistory::default();
    }

    pub(crate) fn install_owned_inputs(
        &mut self,
        inputs: &OwnedRenderScene,
        camera: &RenderCamera,
        elapsed_seconds: f64,
        max_light_count: usize,
        gpu_driven: bool,
    ) -> RenderWorldSyncStats {
        #[cfg(feature = "terrain")]
        if let Some(start) = self.terrain_item_start.take() {
            self.render_items.truncate_suffix(start);
            self.terrain_instances.clear();
            self.terrain_caster_bounds = None;
        }
        let previous_submission = self.commit_marked_submitted_world_history();
        if previous_submission.is_some() {
            self.owned_history.submitted =
                self.origin_token.zip(self.owned_history.installed.clone());
        }
        let publication = &inputs.items;
        let same_origin = self.origin_token == Some(inputs.origin);
        let installed = self.owned_history.installed.as_ref().map(|p| p.cursor);
        let compatible = same_origin
            && self.gpu_driven_facts_captured == gpu_driven
            && self.render_world.owns_scene(inputs.origin.scene_id);
        let repeat = compatible && installed == Some(publication.cursor);
        let delta = publication
            .delta
            .as_ref()
            .filter(|d| compatible && installed == Some(d.base));
        self.clear();
        self.render_world.activate_scene(
            inputs.origin.scene_id,
            &mut self.render_items,
            elapsed_seconds,
        );
        #[cfg(feature = "3dgs")]
        self.render_world
            .install_gaussian_instances(Arc::clone(&inputs.gaussian_instances));
        if repeat {
            let settled_workload =
                previous_submission.and(gpu_driven.then_some(publication.workload));
            self.render_world
                .reuse_published_rows(&self.render_items, settled_workload);
        } else {
            let previous = self
                .owned_history
                .submitted
                .as_ref()
                .filter(|(origin, _)| *origin == inputs.origin)
                .map(|(_, publication)| publication.as_ref());
            let motion = self.render_world.previous_transforms_mut();
            let examined = publication.update_view_motion(previous, delta, motion);
            let workload = if gpu_driven {
                publication.view_workload(motion)
            } else {
                GpuDrivenWorkloadSynopsis::default()
            };
            self.render_items = RenderRows::published(&publication.rows);
            self.render_world.install_published_rows(
                &self.render_items,
                publication,
                delta,
                workload,
                examined,
            );
        }
        self.owned_history.installed = Some(Arc::clone(publication));
        self.gpu_driven_facts_captured = gpu_driven;
        self.gpu_driven_synopsis = self.render_world.synopsis();
        self.scene_id = inputs.origin.scene_id;
        self.origin_token = Some(inputs.origin);
        self.background.clone_from(&inputs.background);
        self.envvironment.clone_from(&inputs.environment);
        self.scene_defines.clone_from(&inputs.shader_defines);
        self.lights.clone_from(&inputs.lights);
        self.lights
            .retain(|light| light_is_visible_for_camera(light, camera));
        self.sort_lights(camera, max_light_count);
        self.apply_view_variants(camera);
        let mut stats = self.render_world.last_stats();
        stats.submitted_history_settled =
            u32::try_from(previous_submission.unwrap_or(0)).unwrap_or(u32::MAX);
        stats
    }

    fn sync_directional_light_storage_buffer(&mut self) {
        let mut upload_cache = std::mem::take(&mut self.directional_light_upload_cache);
        upload_cache.clear();
        upload_cache.reserve(self.directional_light_count().max(1));

        for light in self.directional_lights() {
            upload_cache.push(extracted_light_to_gpu(light));
        }

        if upload_cache.is_empty() {
            upload_cache.push(GpuLightStorage::default());
        }

        let needs_update =
            self.directional_light_storage_buffer.read().as_slice() != upload_cache.as_slice();
        if needs_update {
            self.directional_light_storage_buffer
                .write()
                .clone_from(&upload_cache);
        }

        self.directional_light_upload_cache = upload_cache;
    }

    fn sync_local_light_storage_buffer(&mut self) {
        let mut upload_cache = std::mem::take(&mut self.local_light_upload_cache);
        upload_cache.clear();
        upload_cache.reserve(self.local_light_count.max(1));

        for light in self.local_lights() {
            upload_cache.push(extracted_light_to_gpu(light));
        }

        if upload_cache.is_empty() {
            upload_cache.push(GpuLightStorage::default());
        }

        let needs_update =
            self.local_light_storage_buffer.read().as_slice() != upload_cache.as_slice();
        if needs_update {
            self.local_light_storage_buffer
                .write()
                .clone_from(&upload_cache);
        }

        self.local_light_upload_cache = upload_cache;
    }

    fn sync_local_light_metadata_buffer(&mut self) {
        let new_metadata = LightBufferMetadata {
            total_light_count: self.local_light_count as u32,
            active_local_light_count: self.local_light_count as u32,
            ..Default::default()
        };

        let needs_update = *self.local_light_metadata_buffer.read() != new_metadata;
        if needs_update {
            *self.local_light_metadata_buffer.write() = new_metadata;
        }
    }

    fn sync_environment_uniforms(&mut self, env_map_max_mip_level: f32) {
        let env = &self.envvironment;
        let new_uniforms = EnvironmentUniforms {
            ambient_light: env.ambient,
            directional_light_count: self.directional_light_count() as u32,
            env_map_intensity: env.intensity,
            env_map_rotation: env.rotation,
            env_map_max_mip_level,
            ..Default::default()
        };

        let needs_update = *self.environment_uniforms_buffer.read() != new_uniforms;
        if needs_update {
            *self.environment_uniforms_buffer.write() = new_uniforms;
        }
    }

    #[must_use]
    pub fn has_shadow_casters(&self) -> bool {
        let mesh_casters = self.scene_variants.contains(SceneFeatures::HAS_SHADOWS);
        #[cfg(feature = "3dgs")]
        {
            mesh_casters
                || self
                    .gaussian_instances()
                    .iter()
                    .any(|instance| instance.visible && instance.cast_shadows)
        }
        #[cfg(not(feature = "3dgs"))]
        mesh_casters
    }

    #[inline]
    #[must_use]
    pub(crate) const fn gpu_driven_facts_captured(&self) -> bool {
        self.gpu_driven_facts_captured
    }

    #[inline]
    #[must_use]
    pub(crate) const fn gpu_driven_workload_synopsis(&self) -> GpuDrivenWorkloadSynopsis {
        self.gpu_driven_synopsis
    }

    #[inline]
    #[must_use]
    pub(crate) fn render_world_delta(
        &self,
        cursor: RenderWorldConsumerCursor,
    ) -> RenderWorldDelta<'_> {
        self.render_world.delta_since(cursor)
    }

    #[inline]
    pub(crate) fn acknowledge_render_world_delta(
        &mut self,
        cursor: RenderWorldConsumerCursor,
    ) -> bool {
        self.render_world.acknowledge_delta(cursor)
    }

    /// Record that the queue accepted this RenderWorld authority. This shared
    /// operation is intentionally atomic-marker-only: graph snapshots may
    /// still borrow the extracted scene until the frame arena is reset. The next mutable
    /// extraction commits the submitted transform baseline before activating
    /// another per-scene domain.
    pub(crate) fn mark_world_history_submitted(&self) {
        let cursor = self.render_world.cursor();
        self.submitted_world_history.publish(cursor);
    }

    fn commit_marked_submitted_world_history(&mut self) -> Option<usize> {
        let cursor = self.submitted_world_history.take()?;
        let Some(settled) = self
            .render_world
            .commit_submitted_history(cursor, &self.render_items)
        else {
            // A stale or cross-domain marker must never settle the current
            // authority. Drop the derived cache so the following extraction
            // rebuilds from Scene instead of silently advancing history past
            // work which was not part of this submission.
            self.render_world.invalidate_scene_authority();
            return None;
        };
        self.gpu_driven_synopsis = self.render_world.synopsis();
        Some(settled)
    }

    #[inline]
    #[must_use]
    pub(crate) fn shadow_caster_bounds_union(&self) -> Option<BoundingBox> {
        let bounds = self.render_world.shadow_caster_bounds_union();
        #[cfg(feature = "terrain")]
        if let Some(terrain) = self.terrain_caster_bounds {
            return Some(bounds.map_or(terrain, |bounds| BoundingBox {
                min: bounds.min.min(terrain.min),
                max: bounds.max.max(terrain.max),
            }));
        }
        bounds
    }

    #[cfg(feature = "terrain")]
    pub(crate) fn append_terrain(&mut self, frame: crate::terrain::TerrainFrameSnapshot) {
        self.terrain_item_start = Some(self.render_items.len());
        self.terrain_instances = frame.instances;
        self.terrain_caster_bounds = frame.caster_bounds;
        self.render_items.extend(frame.items);
    }

    #[cfg(all(feature = "terrain", not(target_arch = "wasm32")))]
    pub(crate) fn append_ready_terrain<'a>(
        &mut self,
        frames: impl Iterator<Item = &'a crate::terrain::TerrainFrameSnapshot>,
    ) {
        self.terrain_item_start = Some(self.render_items.len());
        self.terrain_instances.clear();
        self.terrain_caster_bounds = None;
        for frame in frames {
            self.render_items.tail().extend_from_slice(&frame.items);
            self.terrain_instances.extend_from_slice(&frame.instances);
            if let Some(bounds) = frame.caster_bounds {
                self.terrain_caster_bounds = Some(
                    self.terrain_caster_bounds
                        .map_or(bounds, |old| old.union(&bounds)),
                );
            }
        }
    }

    #[cfg(feature = "terrain")]
    pub(crate) fn terrain_items(&self) -> &[ExtractedRenderItem] {
        self.terrain_item_start
            .map_or(&[], |start| self.render_items.suffix(start))
    }

    #[cfg(feature = "terrain")]
    pub(crate) fn has_terrain_items(&self) -> bool {
        !self.terrain_items().is_empty()
    }

    #[cfg(feature = "3dgs")]
    #[inline]
    #[must_use]
    pub(crate) fn gaussian_instances(&self) -> &[ExtractedGaussianInstance] {
        self.render_world.gaussian_instances()
    }

    #[cfg(test)]
    pub(crate) fn initialize_test_render_world(
        &mut self,
        scene_id: u32,
        capture_gpu_facts: bool,
    ) -> RenderWorldConsumerCursor {
        self.scene_id = scene_id;
        self.render_items
            .authored_mut()
            .sort_unstable_by_key(|item| node_order(item.node_handle));
        let test_items = std::mem::take(&mut self.render_items);
        self.render_world
            .activate_scene(scene_id, &mut self.render_items, 0.0);
        self.render_items = test_items;
        self.render_world
            .note_full_rebuild_reason(RenderWorldFullRebuildReason::Cold);
        self.render_world.commit_full_rebuild(
            &self.render_items,
            scene_id,
            1,
            capture_gpu_facts,
            0,
            0,
            false,
            false,
            self.render_items.len(),
        );
        self.gpu_driven_facts_captured = capture_gpu_facts;
        self.gpu_driven_synopsis = self.render_world.synopsis();
        RenderWorldConsumerCursor {
            scene_id,
            revision: 0,
        }
    }

    #[cfg(test)]
    pub(crate) const fn current_test_render_world_cursor(&self) -> RenderWorldConsumerCursor {
        self.render_world.cursor()
    }

    #[cfg(test)]
    pub(crate) fn test_mesh_transforms(&self, node: NodeHandle) -> (Mat4, Mat4) {
        let index = self
            .render_world
            .source_for_node(node)
            .expect("mesh source")
            .index();
        (
            self.render_items[index].world_matrix,
            self.previous_world_matrix(index).unwrap(),
        )
    }

    #[cfg(test)]
    pub(crate) fn set_test_previous_world(&mut self, index: usize, previous: Mat4) {
        let item = &self.render_items[index];
        let motion = self.render_world.previous_transforms_mut();
        if previous == item.world_matrix {
            motion.remove(&item.node_handle);
        } else {
            motion.insert(item.node_handle, previous);
        }
    }

    #[cfg(test)]
    pub(crate) fn mark_test_source_change(
        &mut self,
        source: crate::graph::frame::ExtractedSourceId,
        flags: RenderWorldChangeFlags,
    ) {
        let item = self
            .render_items
            .get(source.index())
            .expect("test RenderWorld source must exist");
        let update = RenderWorldSourceUpdate {
            node: item.node_handle,
            flags,
            previous_geometry: item.geometry,
            previous_material: item.material,
            gpu_facts_valid: self.render_world.gpu_facts_complete(),
        };
        self.render_world.commit_transform_updates(
            &self.render_items,
            std::slice::from_ref(&update),
            1,
            self.gpu_driven_facts_captured,
        );
        self.gpu_driven_synopsis = self.render_world.synopsis();
    }

    fn trim_render_world_scratch(&mut self) {
        self.render_branches.shrink_to_fit();
        self.render_world_pending.shrink_to_fit();
        self.render_world_hierarchy_stack.shrink_to_fit();
        self.render_world_ordered_changes.shrink_to_fit();
        self.render_world_changed_sources.shrink_to_fit();
        self.render_world_inserted_items.shrink_to_fit();
        self.render_world_removed_indices.shrink_to_fit();
        self.material_fact_scratch.shrink_to_fit();
        self.render_world_scratch_underutilized_frames = 0;
    }

    fn maybe_trim_render_world_scratch(&mut self) {
        let underutilized = map_underutilized(&self.render_world_pending)
            || vec_underutilized(&self.render_world_hierarchy_stack)
            || vec_underutilized(&self.render_world_ordered_changes)
            || vec_underutilized(&self.render_world_changed_sources)
            || vec_underutilized(&self.render_world_inserted_items)
            || vec_underutilized(&self.render_world_removed_indices)
            || self.material_fact_scratch.is_underutilized();
        if !underutilized {
            self.render_world_scratch_underutilized_frames = 0;
            return;
        }
        self.render_world_scratch_underutilized_frames = self
            .render_world_scratch_underutilized_frames
            .saturating_add(1);
        if self.render_world_scratch_underutilized_frames >= 300 {
            self.trim_render_world_scratch();
        }
    }

    /// Extract all active render items (no frustum culling).
    ///
    /// Only performs lightweight validity checks:
    /// - `mesh.visible` and `node.visible` flags
    /// - Geometry and material assets exist
    ///
    /// World-space bounding spheres are pre-computed here so the Cull phase
    /// can test each item against multiple `RenderView` frustums without
    /// re-acquiring the geometry read lock.
    #[allow(clippy::too_many_lines)]
    fn extract_render_items(
        render_items: &mut Vec<ExtractedRenderItem>,
        material_facts: &mut MaterialFactScratch,
        capture_gpu_driven_facts: bool,
        scene: &Scene,
        assets: &AssetServer,
    ) -> RenderItemExtractionStatus {
        Self::extract_render_item_candidates(
            render_items,
            material_facts,
            capture_gpu_driven_facts,
            scene,
            assets,
            scene.meshes.iter().map(|(node, mesh)| (node, Some(mesh))),
        )
    }

    fn extract_render_item_candidates<'scene>(
        render_items: &mut Vec<ExtractedRenderItem>,
        material_facts: &mut MaterialFactScratch,
        capture_gpu_driven_facts: bool,
        scene: &'scene Scene,
        assets: &AssetServer,
        candidates: impl IntoIterator<Item = (NodeHandle, Option<&'scene myth_resources::mesh::Mesh>)>,
    ) -> RenderItemExtractionStatus {
        material_facts.begin();
        let geo_guard = assets.geometries.read_lock();
        let mat_guard = assets.materials.read_lock();
        let mut status = RenderItemExtractionStatus::default();
        for (node_handle, mesh) in candidates {
            status.items_examined = status.items_examined.saturating_add(1);
            let Some(mesh) = mesh else {
                continue;
            };
            let Some(node) = scene.nodes.get(node_handle) else {
                continue;
            };
            if !mesh.visible || !node.visible {
                continue;
            }
            let Some(geometry) = geo_guard.get_loaded(mesh.geometry) else {
                status.has_unresolved_assets = true;
                continue;
            };
            let Some(material) = mat_guard.get_loaded(mesh.material) else {
                status.has_unresolved_assets = true;
                continue;
            };
            let Some(facts) =
                material_facts.capture(mesh.material, material, capture_gpu_driven_facts)
            else {
                status.has_unstable_authority = true;
                continue;
            };
            if let Some(item) = extract_render_item(
                scene,
                node_handle,
                node,
                mesh,
                geometry,
                material,
                facts,
                capture_gpu_driven_facts,
                None,
            ) {
                render_items.push(item);
            } else {
                // Visibility was checked above, so failure here is a material
                // coherence race rather than an ineligible source. Retain an
                // unconditional retry latch before acknowledging the Scene.
                status.has_unstable_authority = true;
            }
        }
        status
    }

    fn clear_rows_for_rebuild(&mut self, scene: &Scene, preserve_motion: bool) {
        if preserve_motion {
            for item in self.render_items.authored() {
                if let Some(node) = scene.node(item.node_handle) {
                    self.render_world.track_transform(
                        item.node_handle,
                        item.world_matrix,
                        Mat4::from(node.transform.world_matrix),
                    );
                }
            }
        } else {
            self.render_world.previous_transforms_mut().clear();
        }
        self.render_items.authored_mut().clear();
    }

    /// Advance view deformation history for draw resources consumed by a submitted
    /// frame. Abandoned composers and failed target acquisition never call
    /// this commit boundary.
    pub(crate) fn commit_prepared_draw_history(
        &self,
        skin_poses: &super::view_pose::ExtractedSkinPoses,
        view_poses: &mut super::view_pose::ViewPoseHistory,
        render_lists: &RenderLists,
        draw_plans: &DrawPlanStore,
    ) {
        for &frame_source in draw_plans.emitted_deformation_history_sources() {
            let Some(extracted_source) = render_lists.extracted_source(frame_source) else {
                continue;
            };
            let Some(item) = self.render_item(extracted_source.index()) else {
                continue;
            };
            let skeleton = item
                .skeleton
                .and_then(|key| Some((key, skin_poses.get(key)?)));
            view_poses.commit_source(item.node_handle, item.morph.as_deref(), skeleton);
        }
    }

    /// Extract environment data
    fn extract_environment(&mut self, scene: &Scene) {
        self.background.clone_from(&scene.background.mode);
        self.scene_defines.clone_from(scene.shader_defines());
        self.scene_id = scene.id();
        self.envvironment.clone_from(&scene.environment);
    }

    pub(crate) fn material_publication_revision(&self, handle: MaterialHandle) -> Option<u64> {
        self.material_fact_scratch
            .captures
            .get(&handle)
            .filter(|facts| facts.available)
            .map(|facts| facts.publication_revision)
            .or_else(|| self.render_world.material_publication_revision(handle))
    }

    pub(crate) fn render_item(&self, index: usize) -> Option<&ExtractedRenderItem> {
        if let Some(offset) = index.checked_sub(self.render_items.len()) {
            self.transparent_companions.get(offset)
        } else {
            self.render_items.get(index)
        }
    }

    /// Last successfully submitted model transform for this view and draw source.
    /// A stationary or newly observed source uses its current transform.
    pub fn previous_world_matrix(&self, index: usize) -> Option<Mat4> {
        self.render_item(index)
            .map(|item| self.previous_world_for(index, item))
    }

    pub(crate) fn previous_world_for(&self, index: usize, item: &ExtractedRenderItem) -> Mat4 {
        // The procedural suffix has independent draw transforms, even if its owner
        // also has a mesh. Companion draws after that suffix use their source mesh.
        if (self.render_world.source_index().len()..self.render_items.len()).contains(&index) {
            return item.world_matrix;
        }
        self.render_world.previous_world(item)
    }

    #[cfg(test)]
    pub(crate) fn row_for_node(&self, node: NodeHandle) -> Option<&ExtractedRenderItem> {
        let source = self.render_world.source_for_node(node)?;
        self.render_items.get(source.index())
    }

    /// Get render item count
    #[inline]
    #[must_use]
    pub fn render_item_count(&self) -> usize {
        self.render_items.len()
    }

    /// Check if empty
    #[inline]
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.render_items.is_empty()
    }
}

/// Use the ordinary source's exact geometry/deformation while admitting a
/// separate material authority for the additional draw. Unavailable or incoherent
/// materials and stale/hidden source nodes produce no companion.
fn capture_transparent_companions<'a>(
    assets: &AssetServer,
    requests: &[crate::TransparentCompanion],
    mut source: impl FnMut(NodeHandle) -> Option<&'a ExtractedRenderItem>,
) -> Arc<[ExtractedRenderItem]> {
    let mut seen = FxHashSet::default();
    let mut materials = FxHashMap::default();
    requests
        .iter()
        .filter_map(|request| {
            if !seen.insert(*request) {
                return None;
            }
            let item = source(request.source)?;
            if item.material == request.material {
                return None;
            }
            // Release the asset table before invoking custom material code. All draws
            // of this material must agree with the recipe captured for the world.
            let &(version, identity, pipeline, classification) = materials
                .entry(request.material)
                .or_insert_with(|| {
                    let (material, version, identity) =
                        assets.materials.get_entry_with_identity(request.material)?;
                    let publication = material.try_read_publication()?;
                    let facts = coherent_material_facts(&material, false, &publication);
                    Some((
                        version,
                        identity,
                        facts.material_version,
                        facts.classification,
                    ))
                })
                .as_ref()?;
            item.companion(
                request.material,
                version,
                identity,
                pipeline,
                classification,
            )
        })
        .collect()
}

impl Default for ExtractedScene {
    fn default() -> Self {
        Self::new()
    }
}

#[inline]
pub(crate) fn capture_coherent_material_facts(
    material: &AssetEntry<Material>,
    capture_gpu_driven_facts: bool,
) -> Option<CoherentMaterialFacts> {
    // Never wait for a gameplay/editor writer from the render front end. A
    // busy material is retried through RenderWorld's unstable-authority latch.
    let publication = material.try_read_publication()?;
    Some(coherent_material_facts(
        material,
        capture_gpu_driven_facts,
        &publication,
    ))
}

fn coherent_material_facts(
    material: &Material,
    capture_gpu_driven_facts: bool,
    publication: &myth_resources::material::MaterialPublicationReadGuard<'_>,
) -> CoherentMaterialFacts {
    let settings = material.settings();
    let mut classification = MaterialClassification::empty();
    classification.set(
        MaterialClassification::TRANSPARENT,
        matches!(settings.alpha_mode, AlphaMode::Blend | AlphaMode::BlendMask),
    );
    classification.set(
        MaterialClassification::USES_TRANSMISSION,
        material.use_transmission(),
    );
    classification.set(MaterialClassification::DEPTH_WRITE, settings.depth_write);
    if classification.is_gpu_scene_prefrustum_opaque() {
        let policy = material.pipeline_overrides();
        let forward_depth =
            policy.writes_scene_depth(&settings) && material.data.supports_forward_opaque_depth();
        let far_background = !settings.depth_write
            && settings.depth_test
            && policy.depth_compare == Some(wgpu::CompareFunction::GreaterEqual)
            && policy.resolved_raster_depth_bias() == wgpu::DepthBiasState::default()
            && material.data.is_opaque_far_background();
        classification.set(
            MaterialClassification::FORWARD_OPAQUE_DEPTH,
            (forward_depth || far_background)
                && settings.blend_state.is_none()
                && policy.color_write_mask.unwrap_or(wgpu::ColorWrites::ALL)
                    == wgpu::ColorWrites::ALL,
        );
    }
    CoherentMaterialFacts {
        publication_revision: publication.revision(),
        material_version: material.data.version(),
        classification,
        casts_shadows: settings.alpha_mode != AlphaMode::Blend,
        gpu_scene_compatible: capture_gpu_driven_facts
            && !matches!(&material.data, MaterialType::Custom(_)),
        available: true,
    }
}

#[allow(clippy::too_many_arguments)]
fn extract_render_item(
    scene: &Scene,
    node_handle: NodeHandle,
    node: &myth_scene::node::Node,
    mesh: &myth_resources::mesh::Mesh,
    geometry: &AssetEntry<Geometry>,
    material: &AssetEntry<Material>,
    material_facts: CoherentMaterialFacts,
    capture_gpu_driven_facts: bool,
    previous_morph: Option<&Arc<ExtractedMorph>>,
) -> Option<ExtractedRenderItem> {
    if !mesh.visible || !node.visible {
        return None;
    }

    let RenderItemPose {
        world_matrix,
        world_aabb,
        skeleton,
        item_variant_flags,
    } = extract_render_item_pose(scene, node_handle, node, geometry);

    let material_index = mesh.material.data().as_ffi() as u32;
    let cast_shadows = mesh.cast_shadows && material_facts.casts_shadows;

    let mut item_shader_features = ItemShaderFeatures::empty();
    if skeleton.is_some() {
        item_shader_features.insert(ItemShaderFeatures::HAS_SKINNING);
    }
    if mesh.receive_shadows {
        item_shader_features.insert(ItemShaderFeatures::RECEIVE_SHADOWS);
    }

    let geometry_has_morph_targets = geometry.has_morph_targets();
    let morph = geometry_has_morph_targets.then(|| {
        let selected = ExtractedMorph::capture(mesh, geometry.version, geometry.identity);
        match previous_morph {
            Some(previous) if previous.same_current(&selected) => Arc::clone(previous),
            _ => Arc::new(selected),
        }
    });
    let mut item = ExtractedRenderItem {
        node_handle,
        world_matrix,
        geometry: mesh.geometry,
        material: mesh.material,
        geometry_asset_version: geometry.version,
        geometry_asset_identity: geometry.identity,
        geometry_structure_version: 0,
        geometry_layout_version: 0,
        geometry_topology: geometry.topology,
        geometry_index_format: None,
        geometry_index_count: 0,
        geometry_has_morph_targets,
        morph,
        geometry_has_vertex_attributes: false,
        geometry_has_instanced_attributes: geometry
            .attributes()
            .values()
            .any(|attr| attr.step_mode == wgpu::VertexStepMode::Instance),
        material_asset_version: material.version,
        material_asset_identity: material.identity,
        material_version: material_facts.material_version,
        material_gpu_scene_compatible: false,
        material_index,
        material_classification: material_facts.classification,
        skeleton,
        item_variant_flags,
        item_shader_features,
        cast_shadows,
        receive_shadows: mesh.receive_shadows,
        world_aabb,
    };
    if capture_gpu_driven_facts {
        item.set_gpu_facts(geometry, material_facts.gpu_scene_compatible);
    }
    Some(item)
}

struct RenderItemPose {
    world_matrix: Mat4,
    world_aabb: BoundingBox,
    skeleton: Option<SkeletonKey>,
    item_variant_flags: u32,
}

fn extract_render_item_pose(
    scene: &Scene,
    node_handle: NodeHandle,
    node: &myth_scene::node::Node,
    geometry: &Geometry,
) -> RenderItemPose {
    let node_world = node.transform.world_matrix;
    let world_matrix = Mat4::from(node_world);
    let skin = scene
        .skins
        .get(node_handle)
        .and_then(|binding| Some((binding, scene.skeleton_pool.get(binding.skeleton)?)));
    let skeleton = skin.map(|(binding, _)| binding.skeleton);
    let item_variant_flags =
        u32::from(world_matrix.determinant() < 0.0) | (u32::from(skeleton.is_some()) << 1);
    let world_aabb = if let Some((binding, skeleton)) = skin
        && let Some(local_bounds) = skeleton.local_bounds()
        && let Some(root) = skeleton.root_bone().and_then(|root| scene.node(root))
    {
        // Skeleton bounds are relative to the root bone, not the mesh node.
        // Match the vertex path's model * joint transform: Attached cancels
        // the mesh world matrix; Detached retains its bind-time inverse.
        let bounds_world = match binding.bind_mode {
            myth_scene::BindMode::Attached => root.transform.world_matrix,
            myth_scene::BindMode::Detached => {
                node_world * binding.bind_matrix_inv * root.transform.world_matrix
            }
        };
        local_bounds.transform(&bounds_world)
    } else {
        geometry.bounding_box.transform(&node_world)
    };
    RenderItemPose {
        world_matrix,
        world_aabb,
        skeleton,
        item_variant_flags,
    }
}

/// Preserve an already enriched GPU profile while the public mode is Off.
/// Only authority-stable halves are copied; a changed geometry/material
/// leaves the record deliberately incomplete so RenderWorld schedules one
/// typed profile upgrade when GPU-driven rendering is selected again.
fn preserve_gpu_facts(previous: &ExtractedRenderItem, next: &mut ExtractedRenderItem) -> bool {
    let geometry_stable = previous.geometry == next.geometry
        && previous.geometry_asset_version == next.geometry_asset_version
        && previous.geometry_asset_identity == next.geometry_asset_identity;
    if geometry_stable {
        next.geometry_structure_version = previous.geometry_structure_version;
        next.geometry_layout_version = previous.geometry_layout_version;
        next.geometry_topology = previous.geometry_topology;
        next.geometry_index_format = previous.geometry_index_format;
        next.geometry_index_count = previous.geometry_index_count;
        next.geometry_has_morph_targets = previous.geometry_has_morph_targets;
        next.geometry_has_vertex_attributes = previous.geometry_has_vertex_attributes;
        next.geometry_has_instanced_attributes = previous.geometry_has_instanced_attributes;
    }

    let material_stable = previous.material == next.material
        && previous.material_asset_version == next.material_asset_version
        && previous.material_asset_identity == next.material_asset_identity
        && previous.material_version == next.material_version;
    if material_stable {
        next.material_gpu_scene_compatible = previous.material_gpu_scene_compatible;
    }
    geometry_stable && material_stable
}

fn render_item_fixed_state_eq(a: &ExtractedRenderItem, b: &ExtractedRenderItem) -> bool {
    a.geometry == b.geometry
        && a.material == b.material
        && a.geometry_asset_version == b.geometry_asset_version
        && a.geometry_asset_identity == b.geometry_asset_identity
        && a.geometry_structure_version == b.geometry_structure_version
        && a.geometry_layout_version == b.geometry_layout_version
        && a.geometry_topology == b.geometry_topology
        && a.geometry_index_format == b.geometry_index_format
        && a.geometry_index_count == b.geometry_index_count
        && a.geometry_has_morph_targets == b.geometry_has_morph_targets
        && a.geometry_has_vertex_attributes == b.geometry_has_vertex_attributes
        && a.geometry_has_instanced_attributes == b.geometry_has_instanced_attributes
        && a.material_asset_version == b.material_asset_version
        && a.material_asset_identity == b.material_asset_identity
        && a.material_version == b.material_version
        && a.material_gpu_scene_compatible == b.material_gpu_scene_compatible
        && a.material_index == b.material_index
        && a.material_classification == b.material_classification
        && a.skeleton == b.skeleton
        && a.item_variant_flags == b.item_variant_flags
        && a.item_shader_features == b.item_shader_features
        && a.cast_shadows == b.cast_shadows
        && a.receive_shadows == b.receive_shadows
}

#[inline]
fn vec_underutilized<T>(values: &Vec<T>) -> bool {
    values.capacity() > 1024 && values.len().saturating_mul(4) < values.capacity()
}

#[inline]
fn map_underutilized<K, V>(values: &FxHashMap<K, V>) -> bool {
    values.capacity() > 1024 && values.len().saturating_mul(4) < values.capacity()
}

fn light_is_visible_for_camera(light: &ExtractedLight, camera: &RenderCamera) -> bool {
    match &light.kind {
        LightKind::Directional(_) => true,
        LightKind::Point(point) => {
            point.range > 0.0
                && camera
                    .frustum
                    .intersects_sphere(light.position, point.range)
        }
        LightKind::Spot(spot) => {
            if spot.range <= 0.0 {
                return false;
            }

            let (sphere_center, sphere_radius) =
                spot_bounding_sphere(light.position, light.direction, spot);
            camera
                .frustum
                .intersects_sphere(sphere_center, sphere_radius)
        }
        LightKind::RectArea(area) => {
            area.is_valid()
                && camera
                    .frustum
                    .intersects_sphere(light.position, light.bounding_radius())
        }
    }
}

fn extracted_light_to_gpu(light: &ExtractedLight) -> GpuLightStorage {
    let mut gpu_light = GpuLightStorage {
        color: light.color,
        intensity: light.intensity,
        decay: light.distance_decay,
        position: light.position,
        direction: light.direction,
        flags: light.flags,
        shadow_layer_index: -1,
        ..Default::default()
    };

    match &light.kind {
        LightKind::Directional(_) => {
            gpu_light.light_type = 0;
        }
        LightKind::Point(point) => {
            gpu_light.light_type = 1;
            gpu_light.range = point.range;
        }
        LightKind::Spot(spot) => {
            gpu_light.light_type = 2;
            gpu_light.range = spot.range;
            gpu_light.inner_cone_cos = spot.inner_cone.cos();
            gpu_light.outer_cone_cos = spot.outer_cone.cos();
        }
        LightKind::RectArea(area) => {
            gpu_light.light_type = 3;
            gpu_light.range = area.range;
            gpu_light.area_half_width = light.area_half_width.extend(0.0);
            gpu_light.area_half_height = light.area_half_height.extend(0.0);
        }
    }

    gpu_light
}

fn extracted_light_score(light: &ExtractedLight, camera_position: Vec3) -> f32 {
    let radius = extracted_light_radius(light);
    if radius <= 0.0 || light.intensity <= 0.0 {
        return 0.0;
    }

    let distance = (light.position - camera_position)
        .length()
        .max(LIGHT_SCORE_DISTANCE_FLOOR);
    let score = light.intensity * (radius / distance);
    if score.is_finite() { score } else { 0.0 }
}

fn sort_and_truncate_lights(
    lights: &mut Vec<ExtractedLight>,
    camera_position: Vec3,
    max_light_count: usize,
) -> (usize, usize) {
    lights.sort_unstable_by(
        |lhs, rhs| match (lhs.is_directional(), rhs.is_directional()) {
            (false, false) => {
                let lhs_score = extracted_light_score(lhs, camera_position);
                let rhs_score = extracted_light_score(rhs, camera_position);
                rhs_score
                    .total_cmp(&lhs_score)
                    .then_with(|| lhs.id.cmp(&rhs.id))
            }
            (true, true) => lhs.id.cmp(&rhs.id),
            (false, true) => std::cmp::Ordering::Less,
            (true, false) => std::cmp::Ordering::Greater,
        },
    );

    let visible_light_count = lights.len();
    let mut local_light_count = lights.partition_point(|light| !light.is_directional());
    let directional_light_count = visible_light_count - local_light_count;
    if visible_light_count > max_light_count {
        if directional_light_count >= max_light_count {
            lights.drain(..local_light_count);
            lights.truncate(max_light_count);
            local_light_count = 0;
        } else {
            let retained_local_count = max_light_count - directional_light_count;
            lights.drain(retained_local_count..local_light_count);
            local_light_count = retained_local_count;
        }
    }

    let truncated_count = visible_light_count.saturating_sub(lights.len());
    (local_light_count, truncated_count)
}

fn extracted_light_radius(light: &ExtractedLight) -> f32 {
    match &light.kind {
        LightKind::Directional(_) => 0.0,
        LightKind::Point(point) => point.range,
        LightKind::Spot(spot) => spot_bounding_sphere(light.position, light.direction, spot).1,
        LightKind::RectArea(area) => {
            rect_area_influence_radius(light.area_half_width, light.area_half_height, area.range)
        }
    }
}

fn rect_area_influence_radius(half_width: Vec3, half_height: Vec3, range: f32) -> f32 {
    // A sheared panel is a parallelogram, whose two diagonals may differ.
    // Minkowski expansion by the finite cutoff encloses every illuminated point.
    range
        + (half_width + half_height)
            .length()
            .max((half_width - half_height).length())
}

fn spot_bounding_sphere(position: Vec3, direction: Vec3, spot: &SpotLight) -> (Vec3, f32) {
    let outer_cone_cos = spot.outer_cone.cos();
    if outer_cone_cos < SPOT_TIGHT_SPHERE_COS_THRESHOLD {
        return (position, spot.range);
    }

    let cos_sq = (outer_cone_cos * outer_cone_cos).max(1e-4);
    let radius = 0.5 * spot.range / cos_sq;
    (position + direction * radius, radius)
}

#[cfg(test)]
mod tests {
    use super::{
        ExtractedScene, ItemShaderFeatures, RenderWorldFullRebuildReason,
        SubmittedWorldHistoryMarker, sort_and_truncate_lights, spot_bounding_sphere,
    };
    use glam::{Affine3A, Vec3, Vec4};
    use myth_assets::AssetServer;
    #[cfg(feature = "3dgs")]
    use myth_resources::BoundingBox;
    #[cfg(feature = "3dgs")]
    use myth_resources::gaussian_splat::{
        GaussianAsset, GaussianAssetSettings, GaussianSourceBasis,
    };
    use myth_resources::geometry::Geometry;
    use myth_resources::material::Material;
    use myth_resources::mesh::Mesh;
    use myth_scene::Scene;
    use myth_scene::camera::{Camera, RenderCamera};
    use myth_scene::light::{DirectionalLight, LightKind, PointLight, SpotLight};
    #[cfg(feature = "3dgs")]
    use myth_scene::{
        GaussianGridReveal, GaussianPresentation, GaussianRadialReveal, GaussianRadialRevealFinish,
        GaussianReveal,
    };

    use crate::graph::extracted::ExtractedLight;
    use crate::graph::render_world::RenderWorldConsumerCursor;

    fn test_camera() -> RenderCamera {
        let mut camera = Camera::new_perspective(45.0, 1.0, 0.1);
        camera.update_view_projection(&Affine3A::from_translation(Vec3::new(0.0, 0.0, 5.0)));
        camera.extract_render_camera()
    }

    #[test]
    fn material_fact_scratch_recaptures_changed_and_cross_server_materials() {
        let author = AssetServer::new();
        let handles: Vec<_> = (0..64)
            .map(|_| author.materials.add(Material::new_unlit(Vec4::ONE)))
            .collect();
        let mut scratch = super::MaterialFactScratch::default();
        let author_materials = author.materials.read_lock();
        scratch.begin();
        for &handle in &handles {
            scratch
                .capture(handle, author_materials.get_loaded(handle).unwrap(), false)
                .expect("a published material must be captured");
        }

        let author_handle = handles[0];
        let author_material = author_materials.get_loaded(author_handle).unwrap();
        scratch.begin();
        let before = scratch
            .capture(author_handle, author_material, false)
            .unwrap();
        assert!(
            scratch.touched.len().saturating_mul(2) < scratch.captures.capacity(),
            "the warmed fixture must exercise sparse cleanup"
        );

        author_material
            .as_unlit()
            .unwrap()
            .set_alpha_mode(myth_resources::material::AlphaMode::Blend);
        let changed_expected =
            super::capture_coherent_material_facts(author_material, false).unwrap();
        assert_ne!(before.material_version, changed_expected.material_version);
        assert_ne!(before.classification, changed_expected.classification);
        assert!(
            changed_expected
                .classification
                .contains(super::MaterialClassification::TRANSPARENT)
        );
        assert!(!changed_expected.casts_shadows);

        // The next extraction must observe newly published settings.
        scratch.begin();
        let changed = scratch
            .capture(author_handle, author_material, false)
            .unwrap();
        assert_eq!(
            changed, changed_expected,
            "a new extraction must see committed settings"
        );

        // Another storage may legally reuse the slot; its material has a
        // different draw facts from both prior states (BlendMask casts
        // shadows whereas Blend does not), even if version counters coincide.
        let preview = AssetServer::new();
        let replacement = Material::new_unlit(Vec4::ONE);
        replacement
            .as_unlit()
            .unwrap()
            .set_alpha_mode(myth_resources::material::AlphaMode::BlendMask);
        let preview_handle = preview.materials.add(replacement);
        assert_eq!(preview_handle, author_handle);
        let preview_materials = preview.materials.read_lock();
        let preview_material = preview_materials.get_loaded(preview_handle).unwrap();
        assert_ne!(preview_material.identity, author_material.identity);
        let preview_expected =
            super::capture_coherent_material_facts(preview_material, false).unwrap();
        assert_ne!(preview_expected, before);
        assert_ne!(preview_expected, changed);
        assert!(
            preview_expected
                .classification
                .contains(super::MaterialClassification::TRANSPARENT)
        );
        assert!(preview_expected.casts_shadows);

        scratch.begin();
        let actual = scratch
            .capture(preview_handle, preview_material, false)
            .unwrap();
        assert_eq!(
            actual, preview_expected,
            "scene switching must not combine a new asset identity with stale material facts"
        );
    }

    #[test]
    fn submitted_history_marker_round_trips_split_u64_revision() {
        let marker = SubmittedWorldHistoryMarker::default();
        let cursor = RenderWorldConsumerCursor {
            scene_id: 17,
            revision: 0xfedc_ba98_7654_3210,
        };
        marker.publish(cursor);
        assert_eq!(marker.take(), Some(cursor));
        assert_eq!(marker.take(), None);

        let first = RenderWorldConsumerCursor {
            scene_id: 18,
            revision: 1,
        };
        let queue_latest = RenderWorldConsumerCursor {
            scene_id: 18,
            revision: 2,
        };
        marker.publish(first);
        marker.publish(queue_latest);
        assert_eq!(marker.take(), Some(queue_latest));
    }

    fn extract(
        extracted: &mut ExtractedScene,
        scene: &mut Scene,
        assets: &AssetServer,
    ) -> super::RenderWorldSyncStats {
        scene.update_matrix_world();
        extracted.extract_into(scene, &test_camera(), assets, 0.0, 16, false)
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn owned_scene_recovers_dropped_publication_and_keeps_submitted_pose() {
        let (assets, mut scene, node) = loaded_mesh_fixture();
        let mut producer = ExtractedScene::new();
        let mut consumer = ExtractedScene::new();
        let camera = test_camera();
        let capture = |producer: &mut ExtractedScene, scene: &mut Scene, previous| {
            let frame = scene.publish_frame();
            let (packet, cursor) =
                super::OwnedRenderScene::capture_retained(&frame, producer, &assets, 0.0, previous)
                    .unwrap();
            (packet, cursor)
        };
        let assert_pose = |consumer: &ExtractedScene, current: f32, previous: f32| {
            let item = &consumer.render_items[0];
            assert_eq!(item.world_matrix.w_axis.x.to_bits(), current.to_bits());
            assert_eq!(
                consumer
                    .previous_world_matrix(0)
                    .unwrap()
                    .w_axis
                    .x
                    .to_bits(),
                previous.to_bits()
            );
        };

        let (first, first_cursor) = capture(&mut producer, &mut scene, None);
        consumer.install_owned_inputs(&first, &camera, 0.0, 16, false);
        consumer.mark_world_history_submitted();

        scene.edit_node(node).set_position(2.0, 0.0, 0.0);
        let (abandoned, abandoned_cursor) = capture(&mut producer, &mut scene, Some(first_cursor));
        let sparse = consumer.install_owned_inputs(&abandoned, &camera, 0.0, 16, false);
        assert_eq!(sparse.items_rebuilt, 0);
        assert_eq!(sparse.items_updated, 1);
        assert_eq!(first_cursor.asset_shape(), abandoned_cursor.asset_shape());
        assert_pose(&consumer, 2.0, 0.0);

        scene.edit_node(node).set_position(4.0, 0.0, 0.0);
        let (dropped, dropped_cursor) = capture(&mut producer, &mut scene, Some(abandoned_cursor));
        drop(dropped);

        scene.edit_node(node).set_position(6.0, 0.0, 0.0);
        let (recovered, recovered_cursor) =
            capture(&mut producer, &mut scene, Some(dropped_cursor));
        let recovery = consumer.install_owned_inputs(&recovered, &camera, 0.0, 16, false);
        assert_eq!(recovery.items_rebuilt, 0);
        assert_eq!(
            recovery.full_rebuild_reason,
            RenderWorldFullRebuildReason::SceneExplicit
        );
        assert_pose(&consumer, 6.0, 0.0);

        scene.edit_node(node).set_position(8.0, 0.0, 0.0);
        let (resumed, resumed_cursor) = capture(&mut producer, &mut scene, Some(recovered_cursor));
        let sparse = consumer.install_owned_inputs(&resumed, &camera, 0.0, 16, false);
        assert_eq!(sparse.items_rebuilt, 0);
        assert_pose(&consumer, 8.0, 0.0);
        consumer.mark_world_history_submitted();

        scene.edit_node(node).set_position(10.0, 0.0, 0.0);
        let (next, _) = capture(&mut producer, &mut scene, Some(resumed_cursor));
        consumer.install_owned_inputs(&next, &camera, 0.0, 16, false);
        assert_pose(&consumer, 10.0, 8.0);
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn retained_owned_reentry_uses_last_submitted_pose_after_dense_rows_shift() {
        use std::sync::Arc;
        let (assets, mut scene, first) = loaded_mesh_fixture();
        let mesh = scene.mesh(first).unwrap();
        let other = scene.add_mesh(Mesh::new(mesh.geometry, mesh.material));
        let camera = test_camera();
        let mut producer = ExtractedScene::new();
        let mut consumer = ExtractedScene::new();
        let mut slow_view = ExtractedScene::new();
        let mut cursor = None;
        let mut next = |scene: &mut Scene| {
            let frame = scene.publish_frame();
            let (packet, published) = super::OwnedRenderScene::capture_retained(
                &frame,
                &mut producer,
                &assets,
                0.0,
                cursor,
            )
            .unwrap();
            cursor = Some(published);
            packet
        };
        let pose = |consumer: &ExtractedScene, node| {
            let (current, previous) = consumer.test_mesh_transforms(node);
            (current.w_axis.x, previous.w_axis.x)
        };
        scene.edit_node(first).set_position(1.0, 0.0, 0.0);
        let first_frame = next(&mut scene);
        consumer.install_owned_inputs(&first_frame, &camera, 0.0, 16, true);
        slow_view.install_owned_inputs(&first_frame, &camera, 0.0, 16, true);
        assert!(Arc::ptr_eq(
            consumer.render_world.source_index(),
            slow_view.render_world.source_index()
        ));
        consumer.mark_world_history_submitted();

        // Hide the first row and move its surviving neighbor into that address.
        scene.edit_node(first).set_visible(false);
        scene.edit_node(other).set_position(3.0, 0.0, 0.0);
        consumer.install_owned_inputs(&next(&mut scene), &camera, 0.0, 16, true);
        assert!(consumer.row_for_node(first).is_none());
        assert_eq!(pose(&slow_view, first).0, 1.0);
        assert_eq!(pose(&slow_view, other).0, 0.0);
        assert_eq!(pose(&consumer, other), (3.0, 0.0));

        // Neither the hide nor the move was submitted. Re-entry must recover
        // the prior pose by node identity while the neighbor shifts back.
        scene.edit_node(first).set_position(8.0, 0.0, 0.0);
        scene.edit_node(first).set_visible(true);
        scene.edit_node(other).set_position(4.0, 0.0, 0.0);
        let restored = next(&mut scene);
        let installed = consumer.install_owned_inputs(&restored, &camera, 0.0, 16, true);
        slow_view.install_owned_inputs(&restored, &camera, 0.0, 16, true);
        assert!(Arc::ptr_eq(
            consumer.render_world.source_index(),
            slow_view.render_world.source_index()
        ));
        assert_eq!(pose(&slow_view, first).0, 8.0);
        assert_eq!(installed.items_rebuilt, 0);
        assert_eq!(installed.items_added, 1);
        assert_eq!(installed.shadow_casters_examined, 0);
        let moving = consumer.gpu_driven_workload_synopsis();
        let cold = slow_view.gpu_driven_workload_synopsis();
        assert_eq!(moving.transform_changed_count, 2);
        assert_eq!(cold.transform_changed_count, 0);
        assert_eq!(moving.supported_opaque_count, 2);
        assert_eq!(moving.topology_fingerprint, cold.topology_fingerprint);
        assert_eq!(moving.indexed_primitive_count, cold.indexed_primitive_count);
        let repeat = consumer.install_owned_inputs(&restored, &camera, 0.0, 16, true);
        assert_eq!(repeat.items_examined, 0);
        assert_eq!(consumer.gpu_driven_workload_synopsis(), moving);
        assert_eq!(pose(&consumer, first), (8.0, 1.0));
        assert_eq!(pose(&consumer, other), (4.0, 0.0));

        // Miss a layout and install its successor from frozen pages. The
        // renderer still has the same last successful submission.
        scene.edit_node(first).set_visible(false);
        drop(next(&mut scene));
        scene.edit_node(first).set_position(9.0, 0.0, 0.0);
        scene.edit_node(first).set_visible(true);
        consumer.install_owned_inputs(&next(&mut scene), &camera, 0.0, 16, true);
        assert_eq!(pose(&consumer, first), (9.0, 1.0));
        consumer.mark_world_history_submitted();
        scene.edit_node(first).set_position(10.0, 0.0, 0.0);
        let last = next(&mut scene);
        consumer.install_owned_inputs(&last, &camera, 0.0, 16, true);
        assert_eq!(pose(&consumer, first), (10.0, 9.0));
        assert_eq!(pose(&consumer, other), (4.0, 4.0));
        assert_eq!(
            consumer
                .gpu_driven_workload_synopsis()
                .transform_changed_count,
            1
        );
        consumer.mark_world_history_submitted();
        consumer.install_owned_inputs(&last, &camera, 0.0, 16, true);
        assert_eq!(pose(&consumer, first), (10.0, 10.0));
        assert_eq!(
            consumer
                .gpu_driven_workload_synopsis()
                .transform_changed_count,
            0
        );
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn retained_owned_pages_recover_independently_after_sparse_edits() {
        let (assets, mut scene, first) = loaded_mesh_fixture();
        let mesh = scene.mesh(first).unwrap();
        let (geometry, material) = (mesh.geometry, mesh.material);
        let mut nodes = vec![first];
        nodes.extend((0..128).map(|_| scene.add_mesh(Mesh::new(geometry, material))));
        let mut producer = ExtractedScene::new();
        let mut previous = None;
        let mut capture = |scene: &mut Scene| {
            let (packet, cursor) = super::OwnedRenderScene::capture_retained(
                &scene.publish_frame(),
                &mut producer,
                &assets,
                0.0,
                previous,
            )
            .unwrap();
            previous = Some(cursor);
            packet
        };
        let shared_rows = |a: &super::OwnedRenderScene, b: &super::OwnedRenderScene| {
            let a = &a.items.rows;
            let b = &b.items.rows;
            a.shared_row_count(b)
        };
        let oldest = capture(&mut scene);
        let idle = capture(&mut scene);
        assert_eq!(shared_rows(&oldest, &idle), nodes.len());
        // One moving mesh must not privatize its page for either camera.
        let camera = test_camera();
        let mut moving_view = ExtractedScene::new();
        let mut new_view = ExtractedScene::new();
        moving_view.install_owned_inputs(&idle, &camera, 0.0, 16, true);
        moving_view.mark_world_history_submitted();
        scene.edit_node(nodes[1]).set_position(1.0, 0.0, 0.0);
        let single = capture(&mut scene);
        for (view, expected_previous, entries) in
            [(&mut moving_view, 0.0, 1), (&mut new_view, 1.0, 0)]
        {
            view.install_owned_inputs(&single, &camera, 0.0, 16, true);
            assert_eq!(
                view.previous_world_matrix(1).unwrap().w_axis.x,
                expected_previous
            );
            assert_eq!(view.render_world.previous_transforms_mut().len(), entries);
            assert!(
                view.render_items
                    .iter()
                    .enumerate()
                    .all(|(i, row)| std::ptr::eq(row, single.items.rows.get(i).unwrap()))
            );
        }
        #[cfg(feature = "terrain")]
        {
            // All three draws have the same owner. Only the companion follows the mesh.
            let mesh = moving_view.render_items[1].clone();
            let procedural_pose = glam::Mat4::from_translation(Vec3::Y);
            let local_index = moving_view.render_items.len();
            moving_view.append_terrain(crate::terrain::TerrainFrameSnapshot {
                items: vec![super::ExtractedRenderItem {
                    world_matrix: procedural_pose,
                    ..mesh.clone()
                }],
                ..Default::default()
            });
            moving_view.transparent_companions = [mesh].into();
            assert_eq!(
                moving_view.previous_world_matrix(local_index),
                Some(procedural_pose)
            );
            assert_eq!(
                moving_view.previous_world_matrix(local_index + 1),
                moving_view.previous_world_matrix(1)
            );
        }
        let retry = capture(&mut scene);
        moving_view.install_owned_inputs(&retry, &camera, 0.0, 16, true);
        assert_eq!(moving_view.previous_world_matrix(1).unwrap().w_axis.x, 0.0);
        moving_view.mark_world_history_submitted();
        let settled = moving_view.install_owned_inputs(&retry, &camera, 0.0, 16, true);
        assert_eq!(settled.submitted_history_settled, 1);
        assert_eq!(moving_view.previous_world_matrix(1).unwrap().w_axis.x, 1.0);
        assert!(
            moving_view
                .render_world
                .previous_transforms_mut()
                .is_empty()
        );
        assert!(std::ptr::eq(
            &moving_view.render_items[1],
            single.items.rows.get(1).unwrap()
        ));

        for &i in &[0, 1, 128] {
            scene.edit_node(nodes[i]).set_position(2.0, 0.0, 0.0);
        }
        let moved = capture(&mut scene);
        assert_eq!(shared_rows(&idle, &moved), 64);
        scene.edit_node(nodes[1]).set_position(4.0, 0.0, 0.0);
        let latest = capture(&mut scene);
        assert_eq!(shared_rows(&moved, &latest), 65);
        drop(producer);
        drop(scene);
        drop(assets);

        // Each receiver missed the base. Deliver newest first and verify that
        // subsequent edits left both older generations and the untouched page intact.
        let camera = test_camera();
        for (packet, expected) in [
            (latest, [2.0, 4.0, 0.0, 2.0]),
            (moved, [2.0, 2.0, 0.0, 2.0]),
            (idle, [0.0; 4]),
            (oldest, [0.0; 4]),
        ] {
            let mut cold = ExtractedScene::new();
            let stats = cold.install_owned_inputs(&packet, &camera, 0.0, 16, true);
            assert_eq!(stats.items_examined, 0);
            assert_eq!(stats.shadow_casters_examined, 0);
            assert_eq!(
                cold.gpu_driven_workload_synopsis().supported_opaque_count as usize,
                nodes.len()
            );
            assert_eq!(cold.render_items.len(), nodes.len());
            for (i, x) in [0, 1, 64, 128].into_iter().zip(expected) {
                let item = &cold.render_items[i];
                assert_eq!(item.node_handle, nodes[i]);
                assert_eq!(item.world_matrix.w_axis.x, x);
                assert_eq!(cold.previous_world_matrix(i), Some(item.world_matrix));
            }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn retained_owned_hierarchy_edits_refresh_descendants_and_reconcile_mesh_membership() {
        let (assets, mut scene, leaf) = loaded_mesh_fixture();
        let mesh = scene.mesh(leaf).unwrap();
        let (geometry, material) = (mesh.geometry, mesh.material);
        let branch = scene.add_node(myth_scene::Node::new());
        scene.attach(leaf, branch);
        let new_parent = scene.add_node(myth_scene::Node::new());
        scene.edit_node(new_parent).set_position(4.0, 0.0, 0.0);
        for _ in 0..32 {
            scene.add_mesh(Mesh::new(geometry, material));
        }
        let capture = |producer: &mut ExtractedScene, scene: &mut Scene, previous| {
            let frame = scene.publish_frame();
            let (packet, cursor) =
                super::OwnedRenderScene::capture_retained(&frame, producer, &assets, 0.0, previous)
                    .unwrap();
            (packet, cursor)
        };
        let mut producer = ExtractedScene::new();
        let mut consumer = ExtractedScene::new();
        let camera = test_camera();
        let (first, first_cursor) = capture(&mut producer, &mut scene, None);
        consumer.install_owned_inputs(&first, &camera, 0.0, 16, false);

        scene.edit_node(new_parent).set_scale_xyz(-1.0, 1.0, 1.0);
        scene.attach(branch, new_parent);
        scene.add_node(myth_scene::Node::new());
        let (reparented, reparented_cursor) =
            capture(&mut producer, &mut scene, Some(first_cursor));
        let source = reparented.extraction_stats;
        assert_eq!(
            source.full_rebuild_reason,
            RenderWorldFullRebuildReason::None
        );
        assert!(source.items_examined < source.item_count);
        let installed = consumer.install_owned_inputs(&reparented, &camera, 0.0, 16, false);
        assert_eq!(installed.items_updated, 1);
        let moved = consumer
            .render_items
            .iter()
            .find(|item| item.node_handle == leaf)
            .unwrap();
        assert_eq!(moved.world_matrix.w_axis.x.to_bits(), 4.0_f32.to_bits());
        assert_eq!(moved.item_variant_flags & 1, 1);
        let original = first
            .items
            .rows
            .get(first.items.source_index[&leaf].index())
            .unwrap();
        assert_eq!(original.item_variant_flags & 1, 0);
        let changes = &reparented.items.delta.as_ref().unwrap().changes;
        assert_eq!(changes.len(), 1);
        assert_eq!(changes[0].node, leaf);
        assert_eq!(
            changes[0].flags,
            super::RenderWorldChangeFlags::TRANSFORM | super::RenderWorldChangeFlags::FIXED_STATE
        );

        scene.remove_node(leaf);
        let replacement = scene.add_mesh(Mesh::new(geometry, material));
        let (changed, _) = capture(&mut producer, &mut scene, Some(reparented_cursor));
        let source = changed.extraction_stats;
        assert_eq!(source.items_added, 1);
        assert_eq!(source.items_removed, 1);
        assert!(source.items_examined < source.item_count);
        consumer.install_owned_inputs(&changed, &camera, 0.0, 16, false);
        assert_eq!(consumer.render_items.len(), 33);
        assert!(consumer.render_world.source_for_node(leaf).is_none());
        assert!(consumer.render_world.source_for_node(replacement).is_some());
    }

    #[cfg(not(target_arch = "wasm32"))]
    #[test]
    fn retained_owned_sibling_bone_topology_matches_full_skin_and_shadow_bounds() {
        let (assets, mut scene, mesh) = loaded_mesh_fixture();
        let root = scene.add_node(myth_scene::Node::new());
        let tip = scene.add_node(myth_scene::Node::new());
        scene.attach(tip, root);
        scene.edit_node(tip).set_position(1.0, 1.0, 1.0);
        let parent = scene.add_node(myth_scene::Node::new());
        scene.edit_node(parent).set_position(16.0, 0.0, 0.0);
        let skeleton = scene.add_skeleton(myth_scene::Skeleton::new(
            "sibling rig",
            vec![root, tip],
            vec![Affine3A::IDENTITY; 2],
            0,
        ));
        scene.bind_skeleton(mesh, skeleton, myth_scene::BindMode::Attached);

        let camera = test_camera();
        let mut producer = ExtractedScene::new();
        let mut delta_consumer = ExtractedScene::new();
        let mut full_consumer = ExtractedScene::new();
        let mut previous = None;
        let mut install = |scene: &mut Scene| {
            let frame = scene.publish_frame();
            let (retained, cursor) = super::OwnedRenderScene::capture_retained(
                &frame,
                &mut producer,
                &assets,
                0.0,
                previous,
            )
            .unwrap();
            previous = Some(cursor);
            let (full, _) = super::OwnedRenderScene::capture_retained(
                &frame,
                &mut ExtractedScene::new(),
                &assets,
                0.0,
                None,
            )
            .unwrap();
            let stats = delta_consumer.install_owned_inputs(&retained, &camera, 0.0, 16, false);
            full_consumer.install_owned_inputs(&full, &camera, 0.0, 16, false);

            let actual = delta_consumer.render_items[0].world_aabb;
            let expected = full_consumer.render_items[0].world_aabb;
            assert_eq!(actual.min, expected.min);
            assert_eq!(actual.max, expected.max);
            let actual_shadow = delta_consumer.shadow_caster_bounds_union().unwrap();
            let expected_shadow = full_consumer.shadow_caster_bounds_union().unwrap();
            assert_eq!(actual_shadow.min, expected_shadow.min);
            assert_eq!(actual_shadow.max, expected_shadow.max);
            (stats, actual_shadow)
        };
        let (_, initial) = install(&mut scene);

        scene.attach(root, parent);
        let (moved, moved_shadow) = install(&mut scene);
        assert_eq!(moved.items_updated, 1);
        assert_eq!(moved.items_rebuilt, 0);
        assert!(moved_shadow.min.x > initial.min.x + 10.0);

        // The mesh survives in a different branch and now uses geometry
        // bounds because its root bone disappeared.
        scene.remove_node(root);
        let (detached, detached_shadow) = install(&mut scene);
        assert_eq!(detached.items_updated, 1);
        assert_eq!(detached.items_rebuilt, 0);
        assert!(detached_shadow.max.x < moved_shadow.max.x - 10.0);
    }

    #[test]
    fn rect_area_extraction_preserves_shear_mirroring_and_surface_radiance() {
        use glam::Quat;
        use myth_scene::{Light, Node};

        let assets = AssetServer::new();
        for parent_x_scale in [2.0, -2.0] {
            let mut scene = Scene::new();
            let parent = scene.add_node(Node::new());
            scene
                .edit_node(parent)
                .set_scale_xyz(parent_x_scale, 1.0, 1.0);
            let mut light = Light::new_rect_area(Vec3::new(1.0, 0.5, 0.25), 2.0, 4.0, 2.0, 8.0);
            light.cast_shadows = true;
            light.shadow = Some(myth_scene::ShadowConfig::default());
            let node = scene.add_light_to_parent(light, parent);
            scene
                .edit_node(node)
                .set_rotation(Quat::from_rotation_z(std::f32::consts::FRAC_PI_4));
            let mut extracted = ExtractedScene::new();
            extract(&mut extracted, &mut scene, &assets);
            assert_eq!(extracted.local_light_count(), 1);
            assert_eq!(extracted.directional_light_count(), 0);
            let light = &extracted.lights[0];
            let sqrt_two = std::f32::consts::SQRT_2;
            let expected_width = Vec3::new(parent_x_scale * sqrt_two, sqrt_two, 0.0);
            let expected_height = Vec3::new(-parent_x_scale / sqrt_two, 1.0 / sqrt_two, 0.0);
            assert!(light.area_half_width.abs_diff_eq(expected_width, 1e-5));
            assert!(light.area_half_height.abs_diff_eq(expected_height, 1e-5));
            assert!(
                light.area_half_width.dot(light.area_half_height).abs() > 1.0,
                "hierarchical scale and rotation must retain a sheared panel"
            );
            let expected_normal = if parent_x_scale > 0.0 {
                -Vec3::Z
            } else {
                Vec3::Z
            };
            assert!(light.direction.abs_diff_eq(expected_normal, 1e-5));
            assert!(light.cast_shadows);
            assert!(light.shadow.is_some());
            assert!(
                extracted
                    .scene_variants
                    .contains(super::SceneFeatures::HAS_SHADOWS)
            );

            extracted.prepare_gpu_scene_inputs(0.0);
            let storage = extracted.local_light_storage_buffer.read();
            let gpu = &storage[0];
            assert_eq!(gpu.light_type, 3);
            assert!(
                gpu.area_half_width
                    .abs_diff_eq(expected_width.extend(0.0), 1e-5)
            );
            assert!(
                gpu.area_half_height
                    .abs_diff_eq(expected_height.extend(0.0), 1e-5)
            );
            assert_eq!(
                gpu.intensity.to_bits(),
                2.0_f32.to_bits(),
                "transforms must not renormalize surface radiance"
            );
            assert_eq!(
                gpu.range.to_bits(),
                8.0_f32.to_bits(),
                "panel scale must not change the world-space cutoff"
            );
            assert_eq!(gpu.shadow_layer_index, -1);
            assert_eq!(gpu.point_shadow_index, -1);
            assert_eq!(
                extracted
                    .local_light_metadata_buffer
                    .read()
                    .total_light_count,
                1
            );
        }
    }

    #[test]
    fn rect_area_invalid_inputs_and_collapsed_transforms_are_inert() {
        use myth_scene::Light;

        let assets = AssetServer::new();
        let mut scene = Scene::new();
        for (width, height, range) in [
            (0.0, 2.0, 5.0),
            (-1.0, 2.0, 5.0),
            (f32::NAN, 2.0, 5.0),
            (2.0, 0.0, 5.0),
            (2.0, f32::INFINITY, 5.0),
            (2.0, 2.0, 0.0),
            (2.0, 2.0, -1.0),
            (2.0, 2.0, f32::INFINITY),
        ] {
            scene.add_light(Light::new_rect_area(Vec3::ONE, 1.0, width, height, range));
        }
        for intensity in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            scene.add_light(Light::new_rect_area(Vec3::ONE, intensity, 2.0, 2.0, 5.0));
        }
        scene.add_light(Light::new_rect_area(
            Vec3::splat(f32::NAN),
            1.0,
            2.0,
            2.0,
            5.0,
        ));
        scene.add_light(Light::new_rect_area(
            Vec3::splat(2.0),
            f32::MAX,
            2.0,
            2.0,
            5.0,
        ));
        let collapsed = scene.add_light(Light::new_rect_area(Vec3::ONE, 1.0, 2.0, 2.0, 5.0));
        scene.edit_node(collapsed).set_scale_xyz(0.0, 1.0, 1.0);
        let non_finite = scene.add_light(Light::new_rect_area(Vec3::ONE, 1.0, 2.0, 2.0, 5.0));
        scene
            .edit_node(non_finite)
            .set_position(f32::INFINITY, 0.0, 0.0);
        let mut extracted = ExtractedScene::new();
        extract(&mut extracted, &mut scene, &assets);
        assert_eq!(extracted.local_light_count(), 0);
        extracted.prepare_gpu_scene_inputs(0.0);
        assert_eq!(
            extracted
                .local_light_metadata_buffer
                .read()
                .total_light_count,
            0
        );
    }

    #[test]
    fn rect_area_frustum_culling_covers_the_panel_extent() {
        use myth_scene::Light;

        let assets = AssetServer::new();
        let mut scene = Scene::new();
        // Both centers are outside the view. Only the large panel reaches it.
        let area = scene.add_light(Light::new_rect_area(Vec3::ONE, 1.0, 12.0, 2.0, 1.0));
        scene.edit_node(area).set_position(7.0, 0.0, 0.0);
        let point = scene.add_light(Light::new_point(Vec3::ONE, 1.0, 1.0));
        scene.edit_node(point).set_position(7.0, 0.0, 0.0);
        let mut extracted = ExtractedScene::new();
        extract(&mut extracted, &mut scene, &assets);
        assert_eq!(extracted.local_light_count(), 1);
        assert!(matches!(extracted.lights[0].kind, LightKind::RectArea(_)));
        assert!((extracted.lights[0].bounding_radius() - (1.0 + 37.0_f32.sqrt())).abs() < 1e-5);
    }

    #[test]
    fn rect_area_numerically_degenerate_shear_and_overflow_are_inert() {
        use glam::Quat;
        use myth_scene::{Light, Node};

        let assets = AssetServer::new();
        // Every panel has nonzero geometric area. The first remains stable;
        // the others lose precision, overflow an intermediate, or underflow
        // their cutoff square, matching the fragment and cluster contracts.
        for (scale, range, expected_count) in [
            (Vec3::new(1.0, 1e-3, 1.0), 5.0, 1),
            (Vec3::new(1.0, 1e-5, 1.0), 5.0, 0),
            (Vec3::new(1e10, 1.0, 1.0), 5.0, 0),
            (Vec3::ONE, 2e20, 0),
            (Vec3::ONE, 1e-30, 0),
            (Vec3::splat(1e-6), 5.0, 0),
        ] {
            let mut scene = Scene::new();
            let parent = scene.add_node(Node::new());
            scene
                .edit_node(parent)
                .set_scale_xyz(scale.x, scale.y, scale.z);
            let node = scene.add_light_to_parent(
                Light::new_rect_area(Vec3::ONE, 1.0, 2.0, 2.0, range),
                parent,
            );
            scene
                .edit_node(node)
                .set_rotation(Quat::from_rotation_z(std::f32::consts::FRAC_PI_4));
            let mut extracted = ExtractedScene::new();
            extract(&mut extracted, &mut scene, &assets);
            assert_eq!(
                extracted.local_light_count(),
                expected_count,
                "scale={scale:?}, range={range}"
            );
        }
    }

    fn loaded_mesh_fixture() -> (AssetServer, Scene, myth_scene::NodeHandle) {
        let assets = AssetServer::new();
        let geometry = assets.geometries.add(Geometry::new_box(1.0, 1.0, 1.0));
        let material = assets.materials.add(Material::new_unlit(Vec4::ONE));
        let mut scene = Scene::new();
        let node = scene.add_mesh(Mesh::new(geometry, material));
        (assets, scene, node)
    }

    #[cfg(feature = "3dgs")]
    fn loaded_gaussian_fixture(
        min: Vec3,
        max: Vec3,
    ) -> (AssetServer, Scene, myth_scene::NodeHandle) {
        let assets = AssetServer::new();
        let cloud = assets.gaussian_assets.add(
            GaussianAsset::new_streaming_metadata(
                1,
                0,
                min,
                max,
                GaussianSourceBasis::IDENTITY,
                GaussianAssetSettings::default(),
            )
            .unwrap(),
        );
        let mut scene = Scene::new();
        let node = scene.add_gaussian_asset("caster", cloud);
        (assets, scene, node)
    }

    #[cfg(feature = "3dgs")]
    fn sphere_conservative_test_bounds(bounds: BoundingBox) -> BoundingBox {
        let center = bounds.center();
        let radius = bounds.size().length() * 0.5;
        BoundingBox {
            min: center - Vec3::splat(radius),
            max: center + Vec3::splat(radius),
        }
    }

    #[cfg(feature = "3dgs")]
    fn assert_bounds_near(actual: BoundingBox, expected: BoundingBox) {
        assert!((actual.min - expected.min).abs().max_element() < 1e-5);
        assert!((actual.max - expected.max).abs().max_element() < 1e-5);
    }

    #[test]
    fn static_warm_scene_reuses_dense_items_without_rebuild_or_update() {
        let (assets, mut scene, node) = loaded_mesh_fixture();
        let mut extracted = ExtractedScene::new();

        let cold = extract(&mut extracted, &mut scene, &assets);
        assert_eq!(cold.items_rebuilt, 1);
        let warm = extract(&mut extracted, &mut scene, &assets);

        assert_eq!(warm.item_count, 1);
        assert_eq!(warm.items_reused, 1);
        assert_eq!(warm.items_updated, 0);
        assert_eq!(warm.items_rebuilt, 0);
        assert_eq!(warm.shadow_casters_examined, 0);

        let lanes = |extracted: &ExtractedScene| {
            let mut lists = crate::graph::frame::RenderLists::new();
            crate::graph::culling::collect_draw_intents(
                extracted,
                &mut lists,
                &test_camera(),
                false,
                false,
            );
            (lists.opaque.len(), lists.transparent.len())
        };
        // The first warm extraction validates the retained material; another
        // warm extraction must still produce the actual unchanged draw.
        extract(&mut extracted, &mut scene, &assets);
        assert_eq!(lanes(&extracted), (1, 0));
        let handle = scene.mesh(node).unwrap().material;
        let material = assets.materials.get(handle).unwrap();
        material
            .as_unlit()
            .unwrap()
            .set_alpha_mode(myth_resources::material::AlphaMode::Blend);
        assert!(scene.render_mutations().entries.is_empty());
        extract(&mut extracted, &mut scene, &assets);
        assert_eq!(lanes(&extracted), (0, 1));
        assert!(
            extracted.render_items[0]
                .material_classification
                .contains(super::MaterialClassification::TRANSPARENT)
        );

        extract(&mut extracted, &mut scene, &assets);
        extract(&mut extracted, &mut scene, &assets);
        // A writer without a pipeline-epoch publication must also invalidate
        // a warmed authority. Its previous draw cannot survive a busy gate.
        let writer = material.publication_gate().write();
        extract(&mut extracted, &mut scene, &assets);
        assert!(extracted.render_items.is_empty());
        assert_eq!(lanes(&extracted), (0, 0));
        drop(writer);
        extract(&mut extracted, &mut scene, &assets);
        assert_eq!(lanes(&extracted), (0, 1));

        extract(&mut extracted, &mut scene, &assets);
        extract(&mut extracted, &mut scene, &assets);
        // Repopulating a retained handle can reset its public version. Even
        // equal completed gate revisions cannot alias a different loaded Arc.
        let revision = material.publication_gate().read().revision();
        let replacement = Material::new_unlit(Vec4::ONE);
        while replacement.publication_gate().idle_revision().unwrap() < revision {
            drop(replacement.publication_gate().write());
        }
        assert_eq!(
            replacement.publication_gate().idle_revision(),
            Some(revision)
        );
        assets.materials.insert_ready(handle, replacement);
        extract(&mut extracted, &mut scene, &assets);
        assert_eq!(lanes(&extracted), (1, 0));
        assert!(
            !extracted.render_items[0]
                .material_classification
                .contains(super::MaterialClassification::TRANSPARENT)
        );
    }

    #[test]
    fn independent_render_world_consumers_fail_closed_after_scene_ack_moves_past_them() {
        let (assets, mut scene, node) = loaded_mesh_fixture();
        let mut first = ExtractedScene::new();
        let mut second = ExtractedScene::new();

        extract(&mut first, &mut scene, &assets);
        extract(&mut second, &mut scene, &assets);
        assert_eq!(
            second.render_items[0].world_matrix.w_axis.x.to_bits(),
            0.0_f32.to_bits()
        );

        scene.edit_node(node).set_position(3.0, 0.0, 0.0);
        let first_update = extract(&mut first, &mut scene, &assets);
        assert_eq!(first_update.items_updated, 1);

        // `first` has advanced Scene's compatibility acknowledgement
        // frontier. `second` cannot see the drained per-node entry, so its
        // own cursor coverage proof must force an exact rebuild rather than
        // silently reuse the old transform.
        let second_update = extract(&mut second, &mut scene, &assets);
        assert_eq!(
            second_update.full_rebuild_reason,
            RenderWorldFullRebuildReason::SceneCursorOrIdentityDrift
        );
        assert_eq!(second_update.items_rebuilt, 1);
        assert_eq!(
            second.render_items[0].world_matrix.w_axis.x.to_bits(),
            3.0_f32.to_bits()
        );
    }

    #[test]
    fn extraction_flushes_late_transform_mutations_before_acknowledging_them() {
        let (assets, mut scene, node) = loaded_mesh_fixture();
        let mut extracted = ExtractedScene::new();

        // Deliberately bypass Scene::update_matrix_world: Renderer::begin_frame
        // is a complete public boundary and extraction must not acknowledge a
        // TRS mutation while copying its stale derived matrix.
        extracted.extract_into(&mut scene, &test_camera(), &assets, 0.0, 16, false);
        scene.edit_node(node).set_position(7.0, 0.0, 0.0);
        let changed = extracted.extract_into(&mut scene, &test_camera(), &assets, 0.1, 16, false);

        assert_eq!(changed.items_updated, 1);
        assert_eq!(
            extracted.render_items[0].world_matrix.w_axis.x.to_bits(),
            7.0_f32.to_bits()
        );
        let warm = extracted.extract_into(&mut scene, &test_camera(), &assets, 0.2, 16, false);
        assert_eq!(warm.items_reused, 1);
        assert_eq!(warm.items_updated, 0);
        assert_eq!(warm.items_rebuilt, 0);
    }

    #[test]
    fn enriched_auto_profile_survives_off_mode_transform_without_upgrade_rebuild() {
        let (assets, mut scene, node) = loaded_mesh_fixture();
        let mut extracted = ExtractedScene::new();
        scene.update_matrix_world();
        extracted.extract_into(&mut scene, &test_camera(), &assets, 0.0, 16, true);

        scene.edit_node(node).set_position(1.0, 0.0, 0.0);
        scene.update_matrix_world();
        let off = extracted.extract_into(&mut scene, &test_camera(), &assets, 0.0, 16, false);
        assert_eq!(off.items_updated, 1);
        assert_eq!(off.items_rebuilt, 0);

        scene.update_matrix_world();
        let auto = extracted.extract_into(&mut scene, &test_camera(), &assets, 0.0, 16, true);
        assert_eq!(auto.items_reused, 1);
        assert_eq!(auto.items_rebuilt, 0);
        assert_eq!(auto.full_rebuild_reason, RenderWorldFullRebuildReason::None);
        assert!(extracted.gpu_driven_facts_captured());
    }

    #[test]
    fn visibility_membership_profile_change_reacquires_gpu_facts() {
        let (assets, mut scene, active) = loaded_mesh_fixture();
        let mesh = scene.mesh(active).unwrap();
        let replacement = scene.add_mesh(Mesh::new(mesh.geometry, mesh.material));
        scene.edit_node(replacement).set_visible(false);
        let mut extracted = ExtractedScene::new();
        scene.update_matrix_world();
        extracted.extract_into(&mut scene, &test_camera(), &assets, 0.0, 16, true);
        assert!(extracted.render_world.gpu_facts_complete());
        scene.edit_node(active).set_visible(false);
        scene.edit_node(replacement).set_visible(true);
        extract(&mut extracted, &mut scene, &assets);
        assert!(!extracted.render_world.gpu_facts_complete());
        assert_eq!(extracted.render_items[0].node_handle, replacement);
        scene.update_matrix_world();
        let upgraded = extracted.extract_into(&mut scene, &test_camera(), &assets, 0.0, 16, true);
        assert_eq!(
            upgraded.full_rebuild_reason,
            RenderWorldFullRebuildReason::GpuFactsUpgrade
        );
        assert!(extracted.render_world.gpu_facts_complete());
        assert!(extracted.render_items[0].geometry_index_count > 0);
    }

    #[test]
    fn visibility_membership_preserves_shared_material_shadow_extrema_and_pending_history() {
        let (assets, mut scene, removed) = loaded_mesh_fixture();
        let mesh = scene.mesh(removed).unwrap();
        let (geometry, material) = (mesh.geometry, mesh.material);
        let retained = scene.add_mesh(Mesh::new(geometry, material));
        let added = scene.add_mesh(Mesh::new(geometry, material));
        // The shared material changes to alpha blending. Keep an independent
        // opaque caster so that the final (smaller) shadow bound is observable.
        let opaque = assets.materials.add(Material::new_unlit(Vec4::ONE));
        let caster = scene.add_mesh(Mesh::new(geometry, opaque));
        scene.edit_node(caster).set_position(-3.0, 0.0, 0.0);
        scene.edit_node(removed).set_position(50.0, 0.0, 0.0);
        scene.edit_node(added).set_visible(false);
        let mut extracted = ExtractedScene::new();
        let gpu_extract = |extracted: &mut ExtractedScene, scene: &mut Scene| {
            scene.update_matrix_world();
            extracted.extract_into(scene, &test_camera(), &assets, 0.0, 16, true)
        };
        gpu_extract(&mut extracted, &mut scene);
        let before = extracted.shadow_caster_bounds_union().unwrap();
        scene.edit_node(retained).set_position(2.0, 0.0, 0.0);
        gpu_extract(&mut extracted, &mut scene);
        scene.edit_node(removed).set_visible(false);
        scene.edit_node(added).set_visible(true);
        assets
            .materials
            .get(material)
            .unwrap()
            .as_unlit()
            .unwrap()
            .set_alpha_mode(myth_resources::AlphaMode::Blend);
        let changed = gpu_extract(&mut extracted, &mut scene);
        assert_eq!((changed.items_added, changed.items_removed), (1, 1));
        assert_eq!(changed.items_rebuilt, 0);
        assert_eq!(
            changed.full_rebuild_reason,
            RenderWorldFullRebuildReason::SourceLayoutChanged
        );
        assert_eq!(changed.items_relocated, 1);
        assert!(changed.shadow_union_rebuilt);
        assert!(extracted.shadow_caster_bounds_union().unwrap().max.x < before.max.x);
        assert_eq!(extracted.render_items[0].node_handle, retained);
        assert_eq!(
            extracted.previous_world_matrix(0).unwrap(),
            super::Mat4::IDENTITY
        );
        assert_eq!(extracted.render_items[1].node_handle, added);
        assert_eq!(
            extracted.previous_world_matrix(1).unwrap(),
            extracted.render_items[1].world_matrix
        );
        #[cfg(not(target_arch = "wasm32"))]
        assert!(!extracted.render_world.has_unstable_authority());
        extracted.mark_world_history_submitted();
        let settled = gpu_extract(&mut extracted, &mut scene);
        assert_eq!(settled.submitted_history_settled, 1);
        let mut reference = ExtractedScene::new();
        gpu_extract(&mut reference, &mut scene);
        assert_eq!(
            extracted.render_world.synopsis(),
            reference.render_world.synopsis()
        );
        let expected = reference.shadow_caster_bounds_union().unwrap();
        let actual = extracted.shadow_caster_bounds_union().unwrap();
        assert_eq!((actual.min, actual.max), (expected.min, expected.max));
    }

    #[test]
    fn parent_transform_mutation_updates_descendant_mesh_source() {
        let assets = AssetServer::new();
        let geometry = assets.geometries.add(Geometry::new_box(1.0, 1.0, 1.0));
        let material = assets.materials.add(Material::new_unlit(Vec4::ONE));
        let mut scene = Scene::new();
        let parent = scene.create_node();
        let child = scene.add_mesh_to_parent(Mesh::new(geometry, material), parent);
        let mut extracted = ExtractedScene::new();
        extract(&mut extracted, &mut scene, &assets);

        scene.edit_node(parent).set_position(3.0, 0.0, 0.0);
        let stats = extract(&mut extracted, &mut scene, &assets);

        assert_eq!(stats.items_updated, 1);
        let item = extracted
            .render_items
            .iter()
            .find(|item| item.node_handle == child)
            .expect("descendant mesh source missing");
        // Allow only rounding at this unit-scale parent/child composition.
        assert!((item.world_matrix.w_axis.x - 3.0).abs() <= 3.0 * f32::EPSILON);
        assert!(extracted.test_mesh_transforms(child).1.w_axis.x.abs() <= f32::EPSILON);

        // Skinned sources also depend on their root-bone branch, even when
        // that branch is a sibling of the mesh instead of its ancestor.
        let mut camera = Camera::new_perspective(20.0, 16.0 / 9.0, 0.05);
        camera.update_view_projection(&Affine3A::from_translation(Vec3::new(0.0, 1.7, 3.0)));
        let camera = camera.extract_render_camera();
        let extract_rig = |extracted: &mut ExtractedScene, scene: &mut Scene| {
            let frame = scene.publish_frame();
            extracted.extract_published(
                frame.scene(),
                &frame.mutations(),
                &camera,
                &assets,
                0.0,
                16,
                false,
            )
        };
        let assert_bounds = |actual: myth_resources::BoundingBox,
                             expected: myth_resources::BoundingBox| {
            assert!(
                (actual.min - expected.min).abs().max_element() < 1e-5,
                "min: {actual:?} != {expected:?}"
            );
            assert!(
                (actual.max - expected.max).abs().max_element() < 1e-5,
                "max: {actual:?} != {expected:?}"
            );
        };

        for mode in [
            myth_scene::BindMode::Attached,
            myth_scene::BindMode::Detached,
        ] {
            let mut scene = Scene::new();
            let mesh = scene.add_mesh(Mesh::new(geometry, material));
            let root_parent = scene.add_node(myth_scene::Node::new());
            let root = scene.add_node(myth_scene::Node::new());
            scene.attach(root, root_parent);
            scene.edit_node_transform(root, |transform| {
                transform.rotation = glam::Quat::from_rotation_x(-std::f32::consts::FRAC_PI_2);
            });
            let tip = scene.add_node(myth_scene::Node::new());
            scene.attach(tip, root);
            scene.edit_node(tip).set_position(0.2, 0.1, 2.0);
            let skeleton = scene.add_skeleton(myth_scene::Skeleton::new(
                "rotated sibling root",
                vec![root, tip],
                vec![Affine3A::IDENTITY; 2],
                0,
            ));
            scene.edit_node(mesh).set_position(3.0, 0.0, 0.0);
            scene.update_matrix_world();
            scene.bind_skeleton(mesh, skeleton, mode);

            let mut extracted = ExtractedScene::new();
            extract_rig(&mut extracted, &mut scene);
            let local = *scene.skeleton_pool[skeleton]
                .local_bounds()
                .expect("skeleton bounds must be initialized");
            let root_world = scene.node(root).unwrap().transform.world_matrix;
            let mesh_world = scene.node(mesh).unwrap().transform.world_matrix;
            assert_bounds(
                extracted.render_items[0].world_aabb,
                local.transform(&root_world),
            );
            assert!(
                !camera
                    .frustum
                    .intersects_aabb(&local.transform(&mesh_world)),
                "the fixture must put the old mesh-space bounds outside the closeup"
            );
            let mut lists = crate::graph::frame::RenderLists::new();
            crate::graph::culling::collect_draw_intents(
                &extracted, &mut lists, &camera, false, false,
            );
            assert_eq!(
                lists.opaque.len(),
                1,
                "the visible skin must survive culling"
            );

            let before = extracted.render_items[0].world_aabb;
            let retained_mesh_world = extracted.render_items[0].world_matrix;
            let root_displacement = Vec3::new(4.0, 1.0, -2.0);
            scene.edit_node_transform(root_parent, |transform| {
                transform.position = root_displacement;
            });
            let changed = extract_rig(&mut extracted, &mut scene);
            assert_eq!(changed.items_rebuilt, 0);
            assert_eq!(changed.items_updated, 1);
            assert_eq!(extracted.render_items[0].world_matrix, retained_mesh_world);
            assert_bounds(
                extracted.render_items[0].world_aabb,
                myth_resources::BoundingBox {
                    min: before.min + root_displacement,
                    max: before.max + root_displacement,
                },
            );
            let warm = extract_rig(&mut extracted, &mut scene);
            assert_eq!(warm.items_examined, 0);
            assert_eq!(warm.items_rebuilt, 0);
            assert_eq!(warm.items_updated, 0);
            assert_eq!(warm.items_reused, 1);

            let before = extracted.render_items[0].world_aabb;
            let mesh_displacement = Vec3::new(5.0, 1.0, -2.0);
            scene.edit_node_transform(mesh, |transform| {
                transform.position += mesh_displacement;
            });
            let changed = extract_rig(&mut extracted, &mut scene);
            assert_eq!(changed.items_rebuilt, 0);
            assert_eq!(changed.items_updated, 1);
            let bounds_displacement = if mode == myth_scene::BindMode::Detached {
                mesh_displacement
            } else {
                Vec3::ZERO
            };
            assert_bounds(
                extracted.render_items[0].world_aabb,
                myth_resources::BoundingBox {
                    min: before.min + bounds_displacement,
                    max: before.max + bounds_displacement,
                },
            );
        }
    }

    #[test]
    fn empty_transform_branches_stop_until_a_leaf_acquires_a_mesh() {
        let (assets, mut scene, reference) = loaded_mesh_fixture();
        let reference_mesh = scene.mesh(reference).unwrap();
        let late_mesh = Mesh::new(reference_mesh.geometry, reference_mesh.material);
        let root = scene.add_node(myth_scene::Node::new());
        let attachment = scene.add_to_parent(myth_scene::Node::new(), root);
        let mut tip = root;
        for _ in 0..128 {
            tip = scene.add_to_parent(myth_scene::Node::new(), tip);
        }
        scene.edit_node(root).set_visible(false);
        let mut extracted = ExtractedScene::new();
        extract(&mut extracted, &mut scene, &assets);

        // The escaping Node borrow selects the conservative traversal of this same tree.
        scene.node_mut(root).unwrap().transform.position.x = -1.;
        let conservative = extract(&mut extracted, &mut scene, &assets);
        assert_eq!(conservative.items_examined, 0);
        #[cfg(feature = "rdg_bench_support")]
        assert_eq!(conservative.preparation.propagated_children, 129);
        // Rebuild the branch index once, then measure the next ordinary publication.
        scene.edit_node(root).set_position(0.5, 0., 0.);
        extract(&mut extracted, &mut scene, &assets);
        scene.edit_node(root).set_position(1., 0., 0.);
        let empty = extract(&mut extracted, &mut scene, &assets);
        assert_eq!(empty.items_examined, 0);
        #[cfg(feature = "rdg_bench_support")]
        assert_eq!(empty.preparation.propagated_children, 0);

        // The ancestor was edited before a previously empty leaf received its mesh.
        scene.edit_node(root).set_position(2., 0., 0.);
        scene.set_mesh(attachment, late_mesh);
        let added = extract(&mut extracted, &mut scene, &assets);
        assert_eq!(added.items_added, 1);
        let position = |scene: &ExtractedScene| {
            scene
                .row_for_node(attachment)
                .unwrap()
                .world_matrix
                .w_axis
                .truncate()
        };
        assert_eq!(position(&extracted), Vec3::new(2., 0., 0.));
        scene.edit_node(root).set_position(3., 0., 0.);
        let moved = extract(&mut extracted, &mut scene, &assets);
        assert_eq!(moved.items_updated, 1);
        #[cfg(feature = "rdg_bench_support")]
        {
            assert_eq!(moved.preparation.propagated_children, 2);
            assert_eq!(moved.preparation.ordered_candidates, 1);
        }
        assert_eq!(position(&extracted), Vec3::new(3., 0., 0.));
        assert_eq!(scene.world_transform(tip).unwrap().translation.x, 3.);

        scene.attach(attachment, tip);
        extract(&mut extracted, &mut scene, &assets);
        scene.edit_node(tip).set_position(0., 4., 0.);
        extract(&mut extracted, &mut scene, &assets);
        assert_eq!(position(&extracted), Vec3::new(3., 4., 0.));
    }

    #[test]
    fn one_sided_child_links_keep_the_original_transform_traversal() {
        let (assets, mut scene, mesh) = loaded_mesh_fixture();
        let mut parent = myth_scene::Node::new();
        parent.push_child(mesh);
        let parent = scene.add_node(parent);
        let mut extracted = ExtractedScene::new();
        extract(&mut extracted, &mut scene, &assets);
        scene.edit_node(parent).set_position(5., 0., 0.);
        extract(&mut extracted, &mut scene, &assets);
        assert_eq!(
            extracted.row_for_node(mesh).unwrap().world_matrix.w_axis.x,
            5.
        );
    }

    #[cfg(feature = "3dgs")]
    #[test]
    fn an_existing_empty_branch_can_acquire_a_gaussian_instance() {
        let assets = AssetServer::new();
        let cloud = assets.gaussian_assets.reserve();
        let mut scene = Scene::new();
        let root = scene.add_node(myth_scene::Node::new());
        let leaf = scene.add_to_parent(myth_scene::Node::new(), root);
        let mut extracted = ExtractedScene::new();
        extract(&mut extracted, &mut scene, &assets);
        scene.edit_node(root).set_position(1., 0., 0.);
        assert_eq!(
            extract(&mut extracted, &mut scene, &assets).items_examined,
            0
        );
        scene.edit_node(root).set_position(2., 0., 0.);
        scene.set_gaussian_asset(leaf, cloud);
        extract(&mut extracted, &mut scene, &assets);
        scene.edit_node(root).set_position(3., 0., 0.);
        extract(&mut extracted, &mut scene, &assets);
        let instance = &extracted.gaussian_instances()[0];
        assert_eq!(instance.node_handle, leaf);
        assert_eq!(instance.world_matrix.w_axis.x, 3.);
    }

    #[test]
    fn companion_material_selection_survives_registration_replacement_between_sources() {
        use myth_resources::material::AlphaMode;

        let (assets, mut scene, first) = loaded_mesh_fixture();
        let mesh = scene.mesh(first).unwrap();
        let second = scene.add_mesh(Mesh::new(mesh.geometry, mesh.material));
        let transparent = Material::new_unlit(Vec4::ONE);
        transparent
            .as_unlit()
            .unwrap()
            .set_alpha_mode(AlphaMode::Blend);
        let handle = assets.materials.add(transparent);
        let (_, identity) = assets.materials.get_version_and_identity(handle).unwrap();
        let mut extracted = ExtractedScene::new();
        extract(&mut extracted, &mut scene, &assets);
        let requests = [first, second].map(|source| crate::TransparentCompanion {
            source,
            material: handle,
        });
        let table = parking_lot::RwLockReadGuard::rwlock(&assets.materials.read_lock());
        let mut visits = 0;
        let rows = super::capture_transparent_companions(&assets, &requests, |node| {
            if visits == 1 {
                assert!(table.try_write().is_some());
                assets
                    .materials
                    .insert_ready(handle, Material::new_unlit(Vec4::ZERO));
            }
            visits += 1;
            extracted.row_for_node(node)
        });
        assert_eq!(visits, 2);
        assert_eq!(rows.len(), 2);
        assert!(
            rows.iter()
                .all(|item| item.material_asset_identity == identity)
        );
        assert_ne!(
            assets.materials.get_version_and_identity(handle).unwrap().1,
            identity
        );
    }

    #[test]
    fn companion_draws_admit_only_live_distinct_transparent_materials() {
        use crate::TransparentCompanion;
        use crate::graph::culling::collect_transparent_companion_intents;
        use crate::graph::frame::RenderLists;
        use myth_resources::material::AlphaMode;

        let (assets, mut scene, node) = loaded_mesh_fixture();
        let mesh = scene.mesh(node).expect("source mesh");
        let (geometry, source_material) = (mesh.geometry, mesh.material);
        let hidden = scene.add_mesh(Mesh::new(geometry, source_material));
        scene.edit_node(hidden).set_visible(false);
        let stale = scene.add_mesh(Mesh::new(geometry, source_material));
        scene.remove_node(stale);
        let transparent = Material::new_unlit(Vec4::ONE);
        transparent
            .as_unlit()
            .unwrap()
            .set_alpha_mode(AlphaMode::Blend);
        let blend = assets.materials.add(transparent);
        let opaque = assets.materials.add(Material::new_unlit(Vec4::ONE));
        let missing = assets.materials.reserve();

        let mut producer = ExtractedScene::new();
        let (world, cursor) = super::OwnedRenderScene::capture_retained(
            &scene.publish_frame(),
            &mut producer,
            &assets,
            0.0,
            None,
        )
        .unwrap();
        let camera = test_camera();
        let mut extracted = ExtractedScene::new();
        extracted.install_owned_inputs(&world, &camera, 0.0, 16, false);
        let old = extracted.current_test_render_world_cursor();
        let requests = [
            TransparentCompanion {
                source: stale,
                material: blend,
            },
            TransparentCompanion {
                source: hidden,
                material: blend,
            },
            TransparentCompanion {
                source: node,
                material: missing,
            },
            TransparentCompanion {
                source: node,
                material: opaque,
            },
            TransparentCompanion {
                source: node,
                material: source_material,
            },
            TransparentCompanion {
                source: node,
                material: blend,
            },
            TransparentCompanion {
                source: node,
                material: blend,
            },
        ];
        // Additional draws can be chosen after the extractor has moved on.
        scene.edit_node(node).set_position(3.0, 0.0, 0.0);
        let (next, _) = super::OwnedRenderScene::capture_retained(
            &scene.publish_frame(),
            &mut producer,
            &assets,
            1.0,
            Some(cursor),
        )
        .unwrap();
        drop(producer);
        let next_rows = next.capture_transparent_companions(&assets, &requests);
        assert_eq!(next_rows[0].world_matrix.w_axis.x, 3.0);
        let mut lists = RenderLists::new();
        extracted.transparent_companions = world.capture_transparent_companions(&assets, &requests);
        collect_transparent_companion_intents(&extracted, &mut lists, &camera);
        let [draw] = lists.transparent.as_slice() else {
            panic!("expected exactly one admitted companion");
        };
        assert_eq!(draw.material_handle, blend);
        assert_eq!(draw.geometry_handle, geometry);
        let companion_index = lists.extracted_source(draw.source).unwrap().index();
        let companion = extracted.render_item(companion_index).unwrap();
        assert_eq!(companion.node_handle, node);
        assert_eq!(
            companion.world_matrix,
            extracted.render_items[0].world_matrix
        );

        let warm = extracted.install_owned_inputs(&world, &camera, 1.0, 16, false);
        assert_eq!(warm.items_rebuilt, 0);
        assert_eq!(warm.items_reused, 1);
        assert_eq!(extracted.current_test_render_world_cursor(), old);
        assert!(extracted.render_item(companion_index).is_none());
    }

    #[test]
    fn renderable_visibility_changes_remove_and_restore_dense_source() {
        let (assets, mut scene, node) = loaded_mesh_fixture();
        let mut extracted = ExtractedScene::new();
        extract(&mut extracted, &mut scene, &assets);

        scene.mesh_mut(node).expect("mesh missing").visible = false;
        let hidden = extract(&mut extracted, &mut scene, &assets);
        assert_eq!(hidden.item_count, 0);
        assert!(extracted.render_items.is_empty());

        scene.mesh_mut(node).expect("mesh missing").visible = true;
        let visible = extract(&mut extracted, &mut scene, &assets);
        assert_eq!(visible.item_count, 1);
        assert_eq!(extracted.render_items[0].node_handle, node);
    }

    #[test]
    fn visibility_refresh_reindexes_sources_and_keeps_history_and_pending_assets() {
        let (assets, mut scene, removed) = loaded_mesh_fixture();
        let mesh = scene.mesh(removed).expect("mesh missing");
        let (geometry, material) = (mesh.geometry, mesh.material);
        let retained = scene.add_mesh(Mesh::new(geometry, material));
        let restored = scene.add_mesh(Mesh::new(geometry, material));
        scene.edit_node(restored).set_visible(false);
        let pending_geometry = assets.geometries.reserve();
        let pending = scene.add_mesh(Mesh::new(pending_geometry, material));
        scene.edit_node(pending).set_visible(false);
        for _ in 0..16 {
            let hidden = scene.add_mesh(Mesh::new(geometry, material));
            scene.edit_node(hidden).set_visible(false);
        }
        let mut extracted = ExtractedScene::new();
        extract(&mut extracted, &mut scene, &assets);
        assert_eq!(extracted.render_items[1].node_handle, retained);

        // Abandon this graph after extracting a newer, unsubmitted transform.
        scene.edit_node(retained).set_position(3.0, 0.0, 0.0);
        extract(&mut extracted, &mut scene, &assets);
        let cursor = extracted.current_test_render_world_cursor();
        assert!(extracted.acknowledge_render_world_delta(cursor));

        scene.mesh_mut(removed).expect("mesh missing").visible = false;
        scene.edit_node(restored).set_visible(true);
        scene.edit_node(pending).set_visible(true);
        let refreshed = extract(&mut extracted, &mut scene, &assets);

        assert_eq!(refreshed.items_added, 1);
        assert_eq!(refreshed.items_removed, 1);
        if super::refresh_membership_incrementally() {
            assert_eq!(refreshed.items_examined, 3);
        }
        let delta = extracted.render_world_delta(cursor);
        if super::refresh_membership_incrementally() {
            let layout = delta.membership.expect("exact-base visibility edit");
            assert_eq!(layout.removed, [(0, removed)]);
            assert_eq!(layout.added.len(), 1);
            assert_eq!(
                extracted.render_items[layout.added[0].index()].node_handle,
                restored
            );
        } else {
            assert!(delta.requires_full_rebuild);
        }
        let [retained_item, restored_item] = extracted.render_items.authored() else {
            panic!("expected two visible render items");
        };
        assert_eq!(retained_item.node_handle, retained);
        assert_eq!(
            extracted.previous_world_matrix(0).unwrap(),
            super::Mat4::IDENTITY
        );
        assert_eq!(
            retained_item.world_matrix.w_axis.x.to_bits(),
            3.0_f32.to_bits()
        );
        assert_eq!(restored_item.node_handle, restored);
        assert_eq!(
            extracted.previous_world_matrix(1).unwrap(),
            restored_item.world_matrix
        );
        assert_eq!(
            extracted
                .render_world
                .source_for_node(retained)
                .map(|source| source.index()),
            Some(0),
        );
        assert_eq!(extracted.render_world.source_for_node(removed), None);

        // The membership commit must preserve the newly observed unresolved
        // source so the later publication is visible without a Scene edit.
        assets
            .geometries
            .insert_ready(pending_geometry, Geometry::new_box(1.0, 1.0, 1.0));
        let published = extract(&mut extracted, &mut scene, &assets);
        assert_eq!(published.item_count, 3);
        assert_eq!(
            published.full_rebuild_reason,
            RenderWorldFullRebuildReason::AssetAuthorityDrift,
        );
        assert_eq!(extracted.render_items[2].node_handle, pending);
    }

    #[test]
    fn tracked_topology_rebuild_captures_previous_and_newly_visible_sources() {
        let (assets, mut scene, removed) = loaded_mesh_fixture();
        let mesh = scene.mesh(removed).expect("mesh missing");
        let (geometry, material) = (mesh.geometry, mesh.material);
        let retained = scene.add_mesh(Mesh::new(geometry, material));
        let revealed = scene.add_mesh(Mesh::new(geometry, material));
        scene.edit_node(revealed).set_visible(false);
        for _ in 0..16 {
            let hidden = scene.add_mesh(Mesh::new(geometry, material));
            scene.edit_node(hidden).set_visible(false);
        }
        let mut extracted = ExtractedScene::new();
        extract(&mut extracted, &mut scene, &assets);
        let before = extracted.render_items[1].world_aabb;
        let cursor = extracted.current_test_render_world_cursor();
        assert!(extracted.acknowledge_render_world_delta(cursor));

        scene.remove_node(removed);
        let added = scene.add_mesh_to_parent(Mesh::new(geometry, material), retained);
        scene.edit_node(revealed).set_visible(true);
        // The retained node has no own mutation, but its asset changed.
        assets
            .geometries
            .insert_ready(geometry, Geometry::new_box(2.0, 2.0, 2.0));
        let rebuilt = extract(&mut extracted, &mut scene, &assets);

        assert_eq!(
            rebuilt.full_rebuild_reason,
            RenderWorldFullRebuildReason::TopologyChanged
        );
        assert_eq!(rebuilt.items_added, 2);
        assert_eq!(rebuilt.items_removed, 1);
        if super::refresh_membership_incrementally() {
            assert_eq!(rebuilt.items_examined, 4);
        }
        assert!(extracted.render_world_delta(cursor).requires_full_rebuild);
        let mut expected = [retained, revealed, added];
        expected.sort_unstable_by_key(|node| super::node_order(*node));
        assert!(
            extracted
                .render_items
                .iter()
                .map(|item| item.node_handle)
                .eq(expected)
        );
        let retained = extracted
            .render_items
            .iter()
            .find(|item| item.node_handle == retained)
            .unwrap();
        assert!(retained.world_aabb.min.x < before.min.x);
    }

    #[test]
    fn tracked_topology_rebuild_scans_all_meshes_after_unresolved_asset() {
        let (assets, mut scene, retained) = loaded_mesh_fixture();
        let mesh = scene.mesh(retained).expect("mesh missing");
        let (geometry, material) = (mesh.geometry, mesh.material);
        let pending_geometry = assets.geometries.reserve();
        let pending = scene.add_mesh(Mesh::new(pending_geometry, material));
        for _ in 0..16 {
            let hidden = scene.add_mesh(Mesh::new(geometry, material));
            scene.edit_node(hidden).set_visible(false);
        }
        let mut extracted = ExtractedScene::new();
        assert_eq!(extract(&mut extracted, &mut scene, &assets).item_count, 1);

        assets
            .geometries
            .insert_ready(pending_geometry, Geometry::new_box(1.0, 1.0, 1.0));
        let added = scene.add_mesh(Mesh::new(geometry, material));
        let rebuilt = extract(&mut extracted, &mut scene, &assets);

        assert_eq!(
            rebuilt.full_rebuild_reason,
            RenderWorldFullRebuildReason::TopologyChanged
        );
        assert_eq!(rebuilt.items_examined, 19);
        assert_eq!(rebuilt.item_count, 3);
        assert!(extracted.render_world.source_for_node(pending).is_some());
        assert!(extracted.render_world.source_for_node(added).is_some());
    }

    #[test]
    fn tracked_material_refresh_updates_all_shared_sources_and_preserves_dense_identity() {
        use crate::graph::render_world::RenderWorldChangeFlags;
        use myth_resources::AlphaMode;

        let (assets, mut scene, first) = loaded_mesh_fixture();
        let mesh = scene.mesh(first).expect("shared material source");
        let (geometry, material) = (mesh.geometry, mesh.material);
        let second = scene.add_mesh(Mesh::new(geometry, material));
        let other = assets.materials.add(Material::new_unlit(Vec4::ONE));
        let unrelated = scene.add_mesh(Mesh::new(geometry, other));
        let mut extracted = ExtractedScene::new();
        extract(&mut extracted, &mut scene, &assets);
        let before = extracted.current_test_render_world_cursor();
        assert!(extracted.acknowledge_render_world_delta(before));
        let first_source = extracted.render_world.source_for_node(first);
        let second_source = extracted.render_world.source_for_node(second);
        let unrelated_source = extracted.render_world.source_for_node(unrelated);
        let material = assets.materials.get(material).expect("shared material");
        material
            .as_unlit()
            .unwrap()
            .set_alpha_mode(AlphaMode::Blend);

        let refreshed = extract(&mut extracted, &mut scene, &assets);
        assert_eq!(
            refreshed.full_rebuild_reason,
            RenderWorldFullRebuildReason::None
        );
        assert_eq!(refreshed.items_examined, 2);
        assert_eq!(refreshed.items_updated, 2);
        assert_eq!(extracted.render_world.source_for_node(first), first_source);
        assert_eq!(
            extracted.render_world.source_for_node(second),
            second_source
        );
        assert_eq!(
            extracted.render_world.source_for_node(unrelated),
            unrelated_source
        );
        let delta = extracted.render_world_delta(before);
        assert!(!delta.requires_full_rebuild);
        assert_eq!(delta.changes.len(), 2);
        assert!(
            delta
                .changes
                .iter()
                .all(|change| change.flags == RenderWorldChangeFlags::FIXED_STATE)
        );
        for source in [first_source, second_source] {
            assert!(
                extracted.render_items[source.unwrap().index()]
                    .material_classification
                    .contains(super::MaterialClassification::TRANSPARENT)
            );
        }
        let warm = extract(&mut extracted, &mut scene, &assets);
        assert_eq!(warm.items_reused, 3);
        assert_eq!(warm.items_examined, 0);
    }

    #[test]
    fn unavailable_source_is_rebuilt_when_async_asset_becomes_ready() {
        let assets = AssetServer::new();
        let geometry = assets.geometries.reserve();
        let material = assets.materials.add(Material::new_unlit(Vec4::ONE));
        let mut scene = Scene::new();
        let node = scene.add_mesh(Mesh::new(geometry, material));
        let mut extracted = ExtractedScene::new();

        let unavailable = extract(&mut extracted, &mut scene, &assets);
        assert_eq!(unavailable.item_count, 0);
        let warm_unavailable = extract(&mut extracted, &mut scene, &assets);
        assert_eq!(warm_unavailable.item_count, 0);
        assert_eq!(warm_unavailable.items_rebuilt, 0);

        assets
            .geometries
            .insert_ready(geometry, Geometry::new_box(1.0, 1.0, 1.0));
        let ready = extract(&mut extracted, &mut scene, &assets);

        assert_eq!(ready.item_count, 1);
        assert_eq!(ready.items_rebuilt, 1);
        assert_eq!(
            ready.full_rebuild_reason,
            RenderWorldFullRebuildReason::AssetAuthorityDrift
        );
        assert_eq!(extracted.render_items[0].node_handle, node);
    }

    #[test]
    fn conservative_asset_rebuild_preserves_last_submitted_transform_history() {
        let (assets, mut scene, node) = loaded_mesh_fixture();
        let geometry = scene.mesh(node).expect("mesh missing").geometry;
        let mut extracted = ExtractedScene::new();
        extract(&mut extracted, &mut scene, &assets);

        scene.edit_node(node).set_position(5.0, 0.0, 0.0);
        extract(&mut extracted, &mut scene, &assets);
        assert_eq!(
            extracted
                .previous_world_matrix(0)
                .unwrap()
                .w_axis
                .x
                .to_bits(),
            0.0_f32.to_bits()
        );
        assert_eq!(
            extracted.render_items[0].world_matrix.w_axis.x.to_bits(),
            5.0_f32.to_bits()
        );

        // This graph attempt is intentionally abandoned. An unrelated
        // conservative full rebuild must not promote current to previous.
        assets
            .geometries
            .insert_ready(geometry, Geometry::new_box(2.0, 2.0, 2.0));
        let rebuilt = extract(&mut extracted, &mut scene, &assets);
        assert_eq!(
            rebuilt.full_rebuild_reason,
            RenderWorldFullRebuildReason::AssetAuthorityDrift
        );
        assert_eq!(
            extracted
                .previous_world_matrix(0)
                .unwrap()
                .w_axis
                .x
                .to_bits(),
            0.0_f32.to_bits()
        );
        assert_eq!(
            extracted.render_items[0].world_matrix.w_axis.x.to_bits(),
            5.0_f32.to_bits()
        );

        extracted.mark_world_history_submitted();
        let submitted = extract(&mut extracted, &mut scene, &assets);
        assert_eq!(submitted.submitted_history_settled, 1);
        assert_eq!(
            extracted
                .previous_world_matrix(0)
                .unwrap()
                .w_axis
                .x
                .to_bits(),
            5.0_f32.to_bits()
        );
    }

    #[test]
    fn alternating_scenes_restore_independent_resident_history_domains() {
        let (assets_a, mut scene_a, node_a) = loaded_mesh_fixture();
        let (assets_b, mut scene_b, node_b) = loaded_mesh_fixture();
        scene_a.edit_node(node_a).set_position(2.0, 0.0, 0.0);
        scene_b.edit_node(node_b).set_position(9.0, 0.0, 0.0);
        let mut extracted = ExtractedScene::new();

        extract(&mut extracted, &mut scene_a, &assets_a);
        assert_eq!(
            extracted
                .previous_world_matrix(0)
                .unwrap()
                .w_axis
                .x
                .to_bits(),
            2.0_f32.to_bits()
        );
        extract(&mut extracted, &mut scene_b, &assets_b);
        assert_eq!(
            extracted
                .previous_world_matrix(0)
                .unwrap()
                .w_axis
                .x
                .to_bits(),
            9.0_f32.to_bits()
        );
        let restored = extract(&mut extracted, &mut scene_a, &assets_a);

        assert_eq!(restored.items_reused, 1);
        assert_eq!(restored.resident_domain_count, 2);
        assert_eq!(
            extracted
                .previous_world_matrix(0)
                .unwrap()
                .w_axis
                .x
                .to_bits(),
            2.0_f32.to_bits()
        );
    }

    #[cfg(feature = "3dgs")]
    #[test]
    fn gaussian_only_caster_contributes_finite_conservative_shadow_bounds() {
        let assets = AssetServer::new();
        let cloud = assets.gaussian_assets.add(
            GaussianAsset::new_streaming_metadata(
                1,
                0,
                Vec3::new(-1.0, -2.0, -3.0),
                Vec3::new(1.0, 2.0, 3.0),
                GaussianSourceBasis::IDENTITY,
                GaussianAssetSettings::default(),
            )
            .unwrap(),
        );
        let mut scene = Scene::new();
        let node = scene.add_gaussian_asset("caster", cloud);
        scene
            .edit_node(node)
            .set_position(10.0, 1.0, -4.0)
            .set_cast_shadows(true);
        let mut extracted = ExtractedScene::new();

        extract(&mut extracted, &mut scene, &assets);

        assert!(extracted.has_shadow_casters());
        let bounds = extracted
            .shadow_caster_bounds_union()
            .expect("visible Gaussian caster must extend the shadow union");
        let radius = 14.0_f32.sqrt();
        let center = Vec3::new(10.0, 1.0, -4.0);
        assert!(
            (bounds.min - (center - Vec3::splat(radius)))
                .abs()
                .max_element()
                < 1e-5
        );
        assert!(
            (bounds.max - (center + Vec3::splat(radius)))
                .abs()
                .max_element()
                < 1e-5
        );

        scene.edit_node(node).set_scale(f32::NAN);
        extract(&mut extracted, &mut scene, &assets);
        assert!(extracted.has_shadow_casters());
        assert!(extracted.shadow_caster_bounds_union().is_none());

        scene.edit_node(node).set_scale(1.0).set_visible(false);
        extract(&mut extracted, &mut scene, &assets);
        assert!(!extracted.has_shadow_casters());
        assert!(extracted.shadow_caster_bounds_union().is_none());
    }

    #[cfg(feature = "3dgs")]
    #[test]
    fn radial_presentation_expands_caster_bounds_until_baseline_restore() {
        let (assets, mut scene, node) =
            loaded_gaussian_fixture(Vec3::new(-1.0, -2.0, -3.0), Vec3::new(1.0, 2.0, 3.0));
        let translation = Vec3::new(4.0, -1.0, 2.0);
        let mut reveal = GaussianRadialReveal::new(Vec3::ZERO, 10.0).unwrap();
        reveal.set_progress(0.5).unwrap();
        reveal.set_lift_height(2.0).unwrap();
        reveal.set_oscillation(0.5).unwrap();
        scene
            .edit_node(node)
            .set_position(translation.x, translation.y, translation.z)
            .set_cast_shadows(true);
        assert!(scene.set_gaussian_presentation(
            node,
            GaussianPresentation::new(GaussianReveal::Radial(reveal)),
        ));
        let mut extracted = ExtractedScene::new();

        extract(&mut extracted, &mut scene, &assets);

        let active_aabb = BoundingBox {
            min: translation + Vec3::new(-1.0, -4.5, -3.0),
            max: translation + Vec3::new(1.0, 4.5, 3.0),
        };
        assert_bounds_near(
            extracted.shadow_caster_bounds_union().unwrap(),
            sphere_conservative_test_bounds(active_aabb),
        );

        reveal.set_finish(GaussianRadialRevealFinish::RestoreBaseline);
        reveal.set_progress(1.0).unwrap();
        assert!(scene.set_gaussian_presentation(
            node,
            GaussianPresentation::new(GaussianReveal::Radial(reveal)),
        ));
        let restored = extract(&mut extracted, &mut scene, &assets);

        assert!(restored.shadow_union_rebuilt);
        let baseline = BoundingBox {
            min: translation + Vec3::new(-1.0, -2.0, -3.0),
            max: translation + Vec3::new(1.0, 2.0, 3.0),
        };
        assert_bounds_near(
            extracted.shadow_caster_bounds_union().unwrap(),
            sphere_conservative_test_bounds(baseline),
        );
    }

    #[cfg(feature = "3dgs")]
    #[test]
    fn grid_presentation_unions_swept_volume_and_restores_baseline_at_completion() {
        let (assets, mut scene, node) =
            loaded_gaussian_fixture(Vec3::splat(-0.5), Vec3::splat(0.5));
        let translation = Vec3::new(2.0, 3.0, -4.0);
        let mut reveal = GaussianGridReveal::new(Vec3::new(3.0, -1.0, 0.5), 2.0).unwrap();
        reveal.set_block_size(0.5).unwrap();
        reveal.set_progress(0.25).unwrap();
        scene
            .edit_node(node)
            .set_position(translation.x, translation.y, translation.z)
            .set_cast_shadows(true);
        assert!(scene.set_gaussian_presentation(
            node,
            GaussianPresentation::new(GaussianReveal::Grid(reveal)),
        ));
        let mut extracted = ExtractedScene::new();

        extract(&mut extracted, &mut scene, &assets);

        let baseline = BoundingBox {
            min: translation - Vec3::splat(0.5),
            max: translation + Vec3::splat(0.5),
        };
        let center = translation + reveal.center();
        let extent = Vec3::splat(reveal.swept_radius());
        let active_aabb = baseline.union(&BoundingBox {
            min: center - extent,
            max: center + extent,
        });
        assert_bounds_near(
            extracted.shadow_caster_bounds_union().unwrap(),
            sphere_conservative_test_bounds(active_aabb),
        );

        reveal.set_progress(1.0).unwrap();
        assert!(scene.set_gaussian_presentation(
            node,
            GaussianPresentation::new(GaussianReveal::Grid(reveal)),
        ));
        let restored = extract(&mut extracted, &mut scene, &assets);

        assert!(restored.shadow_union_rebuilt);
        assert_bounds_near(
            extracted.shadow_caster_bounds_union().unwrap(),
            sphere_conservative_test_bounds(baseline),
        );
    }

    #[cfg(feature = "3dgs")]
    #[test]
    fn gaussian_caster_bounds_follow_cast_and_visibility_mutations() {
        let (assets, mut scene, node) =
            loaded_gaussian_fixture(Vec3::splat(-1.0), Vec3::splat(1.0));
        let mut extracted = ExtractedScene::new();

        extract(&mut extracted, &mut scene, &assets);
        assert!(!extracted.has_shadow_casters());
        assert!(extracted.shadow_caster_bounds_union().is_none());

        assert!(scene.set_gaussian_cast_shadows(node, true));
        let enabled = extract(&mut extracted, &mut scene, &assets);
        assert!(enabled.shadow_union_rebuilt);
        assert!(extracted.has_shadow_casters());
        assert!(extracted.shadow_caster_bounds_union().is_some());

        scene.edit_node(node).set_visible(false);
        let hidden = extract(&mut extracted, &mut scene, &assets);
        assert!(hidden.shadow_union_rebuilt);
        assert!(!extracted.has_shadow_casters());
        assert!(extracted.shadow_caster_bounds_union().is_none());

        scene.edit_node(node).set_visible(true);
        let shown = extract(&mut extracted, &mut scene, &assets);
        assert!(shown.shadow_union_rebuilt);
        assert!(extracted.has_shadow_casters());
        assert!(extracted.shadow_caster_bounds_union().is_some());

        assert!(scene.set_gaussian_cast_shadows(node, false));
        let disabled = extract(&mut extracted, &mut scene, &assets);
        assert!(disabled.shadow_union_rebuilt);
        assert!(!extracted.has_shadow_casters());
        assert!(extracted.shadow_caster_bounds_union().is_none());
    }

    #[cfg(feature = "3dgs")]
    #[test]
    fn gaussian_instances_follow_incremental_mutations_and_scene_residency() {
        let assets = AssetServer::new();
        let first_cloud = assets.gaussian_assets.reserve();
        let replacement_cloud = assets.gaussian_assets.reserve();
        let other_cloud = assets.gaussian_assets.reserve();
        let mut first_scene = Scene::new();
        let first_node = first_scene.add_gaussian_asset("first", first_cloud);
        let mut other_scene = Scene::new();
        other_scene.add_gaussian_asset("other", other_cloud);
        let mut extracted = ExtractedScene::new();

        extract(&mut extracted, &mut first_scene, &assets);
        let first = extracted.gaussian_instances();
        assert_eq!(first.len(), 1);
        assert_eq!(first[0].node_handle, first_node);
        assert_eq!(first[0].asset_handle, first_cloud);
        assert!(first[0].visible);

        first_scene
            .edit_node(first_node)
            .set_position(4.0, 0.0, 0.0)
            .set_visible(false);
        first_scene.set_gaussian_asset(first_node, replacement_cloud);
        let updated = extract(&mut extracted, &mut first_scene, &assets);
        assert_eq!(
            updated.full_rebuild_reason,
            RenderWorldFullRebuildReason::None
        );
        let first = extracted.gaussian_instances();
        assert_eq!(first[0].asset_handle, replacement_cloud);
        assert!(!first[0].visible);
        assert_eq!(first[0].world_matrix.w_axis.x.to_bits(), 4.0_f32.to_bits());

        extract(&mut extracted, &mut other_scene, &assets);
        assert_eq!(extracted.gaussian_instances()[0].asset_handle, other_cloud);
        let restored = extract(&mut extracted, &mut first_scene, &assets);
        assert_eq!(
            restored.full_rebuild_reason,
            RenderWorldFullRebuildReason::None
        );
        let first = extracted.gaussian_instances();
        assert_eq!(first[0].asset_handle, replacement_cloud);
        assert!(!first[0].visible);
        assert_eq!(first[0].world_matrix.w_axis.x.to_bits(), 4.0_f32.to_bits());
    }

    #[test]
    fn evicted_scene_cursor_cannot_aba_a_same_revision_cold_domain() {
        let assets = AssetServer::new();
        let geometry = assets.geometries.add(Geometry::new_box(1.0, 1.0, 1.0));
        let material = assets.materials.add(Material::new_unlit(Vec4::ONE));
        let mut scenes = (0..6)
            .map(|_| {
                let mut scene = Scene::new();
                scene.add_mesh(Mesh::new(geometry, material));
                scene
            })
            .collect::<Vec<_>>();
        let mut extracted = ExtractedScene::new();

        extract(&mut extracted, &mut scenes[0], &assets);
        let old_cursor = extracted.current_test_render_world_cursor();
        for scene in &mut scenes[1..] {
            extract(&mut extracted, scene, &assets);
        }

        let cold = extract(&mut extracted, &mut scenes[0], &assets);
        assert_eq!(cold.full_rebuild_reason, RenderWorldFullRebuildReason::Cold);
        let stale_delta = extracted.render_world_delta(old_cursor);
        assert!(stale_delta.requires_full_rebuild);

        let new_cursor = extracted.current_test_render_world_cursor();
        assert!(extracted.acknowledge_render_world_delta(new_cursor));
        assert!(
            !extracted
                .render_world_delta(new_cursor)
                .requires_full_rebuild
        );
    }

    #[test]
    fn unchanged_renderable_mutation_is_examined_but_not_updated() {
        let (assets, mut scene, node) = loaded_mesh_fixture();
        let mut extracted = ExtractedScene::new();
        extract(&mut extracted, &mut scene, &assets);

        // Mutable access records a conservative RENDERABLE mutation even
        // though this assignment preserves the exact source state.
        scene.mesh_mut(node).expect("mesh missing").visible = true;
        let stats = extract(&mut extracted, &mut scene, &assets);

        assert_eq!(stats.items_examined, 1);
        assert_eq!(stats.items_updated, 0);
        assert_eq!(stats.items_reused, 1);
    }

    #[test]
    fn item_shader_features_resolve_to_four_shared_canonical_variants() {
        for bits in 0..4 {
            let features = ItemShaderFeatures::from_bits_retain(bits);
            let defines = features.shader_defines();
            assert_eq!(
                defines.contains("HAS_SKINNING"),
                features.contains(ItemShaderFeatures::HAS_SKINNING)
            );
            assert_eq!(
                defines.contains("RECEIVE_SHADOWS"),
                features.contains(ItemShaderFeatures::RECEIVE_SHADOWS)
            );
            assert!(std::ptr::eq(defines, features.shader_defines()));
        }

        let retained_unknown =
            ItemShaderFeatures::from_bits_retain(0x80 | ItemShaderFeatures::RECEIVE_SHADOWS.bits());
        let canonical = ItemShaderFeatures::RECEIVE_SHADOWS.shader_defines();
        assert!(std::ptr::eq(retained_unknown.shader_defines(), canonical));
    }

    fn directional_light(id: u64) -> ExtractedLight {
        ExtractedLight {
            id,
            color: Vec3::ONE,
            intensity: 1.0,
            distance_decay: 0.0,
            flags: 0,
            cast_shadows: false,
            kind: LightKind::Directional(DirectionalLight {}),
            position: Vec3::ZERO,
            direction: -Vec3::Z,
            area_half_width: Vec3::ZERO,
            area_half_height: Vec3::ZERO,
            shadow: None,
        }
    }

    fn point_light(id: u64, position: Vec3, intensity: f32, range: f32) -> ExtractedLight {
        ExtractedLight {
            id,
            color: Vec3::ONE,
            intensity,
            distance_decay: 0.0,
            flags: 0,
            cast_shadows: false,
            kind: LightKind::Point(PointLight { range }),
            position,
            direction: -Vec3::Z,
            area_half_width: Vec3::ZERO,
            area_half_height: Vec3::ZERO,
            shadow: None,
        }
    }

    fn spot_light(id: u64, position: Vec3, intensity: f32, range: f32) -> ExtractedLight {
        ExtractedLight {
            id,
            color: Vec3::ONE,
            intensity,
            distance_decay: 0.0,
            flags: 0,
            cast_shadows: false,
            kind: LightKind::Spot(SpotLight {
                range,
                inner_cone: 0.25,
                outer_cone: 0.5,
            }),
            position,
            direction: -Vec3::Z,
            area_half_width: Vec3::ZERO,
            area_half_height: Vec3::ZERO,
            shadow: None,
        }
    }

    #[test]
    fn partition_sort_and_truncate_keeps_directional_lights_in_tail_segment() {
        let mut lights = vec![
            point_light(1, Vec3::new(0.0, 0.0, -4.0), 4.0, 6.0),
            directional_light(2),
            spot_light(3, Vec3::new(0.0, 0.0, -2.0), 2.0, 5.0),
        ];

        let (local_light_count, truncated_count) =
            sort_and_truncate_lights(&mut lights, Vec3::ZERO, usize::MAX);

        assert_eq!(local_light_count, 2);
        assert_eq!(truncated_count, 0);
        assert_eq!(
            lights.iter().map(|light| light.id).collect::<Vec<_>>(),
            vec![1, 3, 2]
        );
    }

    #[test]
    fn partition_sort_and_truncate_preserves_directional_lights_when_capping_locals() {
        let mut lights = vec![
            point_light(1, Vec3::new(0.0, 0.0, -12.0), 2.0, 3.0),
            point_light(2, Vec3::new(0.0, 0.0, -3.0), 4.0, 10.0),
            spot_light(3, Vec3::new(0.0, 0.0, -5.0), 3.0, 9.0),
            directional_light(4),
        ];

        let (local_light_count, truncated_count) =
            sort_and_truncate_lights(&mut lights, Vec3::ZERO, 2);

        assert_eq!(local_light_count, 1);
        assert_eq!(truncated_count, 2);
        assert_eq!(
            lights.iter().map(|light| light.id).collect::<Vec<_>>(),
            vec![2, 4]
        );
    }

    #[test]
    fn sort_and_truncate_reuses_the_input_allocation() {
        let mut lights = Vec::with_capacity(16);
        lights.extend([
            directional_light(9),
            point_light(2, Vec3::new(0.0, 0.0, -3.0), 4.0, 10.0),
            directional_light(4),
            point_light(1, Vec3::new(0.0, 0.0, -12.0), 2.0, 3.0),
        ]);
        let allocation = lights.as_ptr();
        let capacity = lights.capacity();

        let (local_light_count, truncated_count) =
            sort_and_truncate_lights(&mut lights, Vec3::ZERO, 3);

        assert_eq!(lights.as_ptr(), allocation);
        assert_eq!(lights.capacity(), capacity);
        assert_eq!(local_light_count, 1);
        assert_eq!(truncated_count, 1);
        assert_eq!(
            lights.iter().map(|light| light.id).collect::<Vec<_>>(),
            vec![2, 4, 9]
        );
    }

    #[test]
    fn sort_and_truncate_prefers_lowest_directional_ids_at_tight_capacity() {
        let mut lights = vec![
            point_light(1, Vec3::new(0.0, 0.0, -3.0), 4.0, 10.0),
            directional_light(9),
            directional_light(4),
            directional_light(7),
        ];

        let (local_light_count, truncated_count) =
            sort_and_truncate_lights(&mut lights, Vec3::ZERO, 2);

        assert_eq!(local_light_count, 0);
        assert_eq!(truncated_count, 2);
        assert_eq!(
            lights.iter().map(|light| light.id).collect::<Vec<_>>(),
            vec![4, 7]
        );
    }

    #[test]
    fn sort_and_truncate_preserves_local_id_tie_breaking() {
        let mut lights = vec![
            point_light(9, Vec3::new(0.0, 0.0, -5.0), 2.0, 10.0),
            point_light(4, Vec3::new(0.0, 0.0, -5.0), 2.0, 10.0),
            directional_light(7),
        ];

        let (local_light_count, truncated_count) =
            sort_and_truncate_lights(&mut lights, Vec3::ZERO, usize::MAX);

        assert_eq!(local_light_count, 2);
        assert_eq!(truncated_count, 0);
        assert_eq!(
            lights.iter().map(|light| light.id).collect::<Vec<_>>(),
            vec![4, 9, 7]
        );
    }

    #[test]
    fn narrow_spot_uses_tighter_bounding_sphere() {
        let spot = SpotLight {
            range: 12.0,
            inner_cone: 0.1,
            outer_cone: 0.3,
        };

        let (center, radius) = spot_bounding_sphere(Vec3::ZERO, -Vec3::Z, &spot);

        assert!(radius > spot.range * 0.5);
        assert!(center.z < 0.0);
    }
}
