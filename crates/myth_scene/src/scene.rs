use std::any::Any;
use std::borrow::Cow;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use myth_animation::{AnimationMixer, AnimationTarget};
#[cfg(all(feature = "frame_timeline", not(target_arch = "wasm32")))]
use myth_core::frame_timeline::{self, FrameKeys};
use myth_core::{NodeHandle, SkeletonKey, Transform};
use myth_gizmos::HelperBatch;
#[cfg(feature = "3dgs")]
use myth_resources::GaussianAssetHandle;
use myth_resources::Input;
use myth_resources::bloom::BloomSettings;
use myth_resources::mesh::Mesh;
use myth_resources::shader_defines::ShaderDefines;
use myth_resources::ssao::SsaoSettings;
use myth_resources::ssgi::SsgiSettings;
use myth_resources::ssr::SsrSettings;
use myth_resources::ssss::SsssSettings;
use myth_resources::tone_mapping::ToneMappingSettings;

#[cfg(feature = "terrain")]
use crate::TerrainInstance;
use crate::background::{BackgroundMode, BackgroundSettings};
use crate::camera::Camera;
use crate::environment::Environment;
#[cfg(feature = "3dgs")]
use crate::gaussian::{
    GaussianInstance, GaussianLodConstraint, GaussianNativeApproximateMaterial,
    GaussianNativeSurfaceSettings, GaussianPresentation,
};
use crate::light::Light;
use crate::mutation::{
    SceneFullRebuildReasons, SceneMutationBatch, SceneMutationCursor, SceneMutationFlags,
    SceneMutationJournal, SceneMutationJournalStats, SceneStorage, SceneStorageGenerations,
    SceneStorageStamp,
};
use crate::node::Node;
use crate::node_editor::NodeEditor;
use crate::skeleton::{BindMode, Skeleton, SkinBinding};
use crate::transform_system;
use crate::visibility_changes::{
    NodeVisibilityChanges, NodeVisibilityCursor, NodeVisibilityJournal,
};
use crate::world_marker::WorldMarkerBatch;
use glam::{Affine3A, Quat, Vec3};
use rustc_hash::{FxBuildHasher, FxHashMap, FxHashSet};
use slotmap::{SecondaryMap, SlotMap, SparseSecondaryMap};

static NEXT_SCENE_ID: AtomicU32 = AtomicU32::new(1);

/// Benchmark-only consecutive sections of one completed simulation update.
/// Timer storage and reads are absent without `scene_bench_support`.
#[cfg(feature = "scene_bench_support")]
#[derive(Debug, Clone, Copy, Default)]
pub struct SceneUpdateTimings {
    pub elapsed_ns: [u64; 10],
    pub skeletons: SkeletonUpdateTimings,
    pub behavior_instances: usize,
    pub behavior_classes_sampled: bool,
    pub behavior_classes: [BehaviorClassTiming; 16],
}

/// Nested work and consecutive CPU intervals from the simulation's skeleton pass.
/// Render-only flushes do not replace this completed-update sample.
#[cfg(feature = "scene_bench_support")]
#[derive(Debug, Clone, Copy, Default)]
pub struct SkeletonUpdateTimings {
    /// Binding scan and last-binding-wins deduplication, including scratch setup.
    pub collect_dedup_ns: u64,
    /// Joint computation, lazy bounds and prepared-state publication.
    pub compute_ns: u64,
    /// Skin bindings visited, including bindings whose node is absent.
    pub bindings_scanned: usize,
    /// Distinct skeleton keys selected by bindings with a live node.
    pub unique_skeletons: usize,
    /// Joint slots examined in skeletons that reached matrix computation.
    pub joints_checked: usize,
    /// Computed palettes whose existing CPU buffer version changed.
    pub palettes_changed: usize,
}

/// Actual Update callback costs on sparse sampled updates, excluding scheduler
/// world-matrix refreshes. The final slot aggregates types beyond fifteen.
#[cfg(feature = "scene_bench_support")]
#[derive(Debug, Clone, Copy, Default)]
pub struct BehaviorClassTiming {
    pub name: &'static str,
    pub calls: u32,
    pub elapsed_ns: u64,
}

#[cfg(feature = "scene_bench_support")]
impl SceneUpdateTimings {
    pub const SECTION_NAMES: [&'static str; 10] = [
        "initial_transforms",
        "begin_behaviors",
        "before_animation_behaviors",
        "animations",
        "after_animation_behaviors",
        "finish_behaviors",
        "final_transforms",
        "skeletons",
        "morph_weights",
        "shader_defines",
    ];
}

#[cfg(feature = "scene_bench_support")]
struct SceneUpdateProbe {
    last: web_time::Instant,
    sample: SceneUpdateTimings,
}

#[cfg(feature = "scene_bench_support")]
impl SceneUpdateProbe {
    fn new() -> Self {
        Self {
            last: web_time::Instant::now(),
            sample: SceneUpdateTimings::default(),
        }
    }

    fn mark(&mut self, index: usize) {
        let now = web_time::Instant::now();
        self.sample.elapsed_ns[index] = now
            .saturating_duration_since(self.last)
            .as_nanos()
            .min(u128::from(u64::MAX)) as u64;
        self.last = now;
    }
}
const SCENE_FRONTEND_AUTO_TRIM_IDLE_ACKNOWLEDGEMENTS: u16 = 300;

/// Trait for scene update logic.
///
/// Allows users to define custom behavior scripts that update
/// along with the scene lifecycle each frame.
///
/// # Example
///
/// ```rust,ignore
/// struct RotateScript {
///     target: NodeHandle,
///     speed: f32,
/// }
///
/// impl SceneLogic for RotateScript {
///     fn update(&mut self, scene: &mut Scene, input: &Input, dt: f32) {
///         if let Some(node) = scene.node_mut(self.target) {
///             node.transform.rotation *= Quat::from_rotation_y(self.speed * dt);
///         }
///     }
/// }
/// ```
pub trait SceneLogic: Any + Send + Sync + 'static {
    /// Concrete callback identity for sparse benchmark attribution only.
    #[cfg(feature = "scene_bench_support")]
    fn bench_type_name(&self) -> &'static str {
        std::any::type_name::<Self>()
    }

    /// Compatibility update hook. New behaviors can implement `update_context`.
    fn update(&mut self, _scene: &mut Scene, _input: &Input, _dt: f32) {}

    /// Runs immediately before the first simulation update of an activation.
    fn on_start(&mut self, _context: &mut crate::BehaviorContext<'_>) -> crate::BehaviorResult {
        Ok(())
    }

    /// Context-aware simulation hook; existing implementations of `update`
    /// continue working unchanged through this default adapter.
    fn update_context(
        &mut self,
        context: &mut crate::BehaviorContext<'_>,
    ) -> crate::BehaviorResult {
        context.update_legacy(self);
        Ok(())
    }

    /// Explicit teardown on disable/removal/shutdown. Rendering and Drop never
    /// execute this hook implicitly.
    fn on_stop(&mut self, _context: &mut crate::BehaviorContext<'_>) -> crate::BehaviorResult {
        Ok(())
    }
}

/// Syntactic sugar: allows using closures directly as scene logic.
pub struct CallbackLogic<F>(pub F);
impl<F> SceneLogic for CallbackLogic<F>
where
    F: FnMut(&mut Scene, &Input, f32) + Send + Sync + 'static,
{
    fn update(&mut self, scene: &mut Scene, input: &Input, dt: f32) {
        (self.0)(scene, input, dt);
    }
}

/// Tag component indicating a split primitive node.
#[derive(Debug, Clone, Copy, Default)]
pub struct SplitPrimitiveTag;

/// Panic-safe exact-edit boundary for public Transform callbacks. Cached
/// matrices and dirty bits are restored unconditionally; a successful commit
/// writes back only local TRS.
struct TransformEditTransaction<'a> {
    transform: &'a mut Transform,
    before: Transform,
    committed: bool,
}

impl<'a> TransformEditTransaction<'a> {
    fn new(transform: &'a mut Transform) -> Self {
        Self {
            before: *transform,
            transform,
            committed: false,
        }
    }

    fn transform(&mut self) -> &mut Transform {
        self.transform
    }

    fn commit(mut self) -> bool {
        let after = (
            self.transform.position,
            self.transform.rotation,
            self.transform.scale,
        );
        let before = (
            self.before.position,
            self.before.rotation,
            self.before.scale,
        );
        *self.transform = self.before;
        if after != before {
            self.transform.position = after.0;
            self.transform.rotation = after.1;
            self.transform.scale = after.2;
        }
        self.committed = true;
        after != before
    }
}

impl Drop for TransformEditTransaction<'_> {
    fn drop(&mut self) {
        if !self.committed {
            *self.transform = self.before;
        }
    }
}

#[derive(Debug)]
struct TransformUpdateState {
    full_traversal_required: bool,
    observed_nodes_storage_generation: SceneStorageStamp,
    dirty_roots: Vec<NodeHandle>,
    dirty_root_set: FxHashSet<NodeHandle>,
    settle_roots: Vec<NodeHandle>,
    settle_root_set: FxHashSet<NodeHandle>,
    settle_full_traversal: bool,
    update_stack: Vec<(NodeHandle, Affine3A, bool)>,
    settle_stack: Vec<NodeHandle>,
    #[cfg(all(feature = "parallel_transforms", not(target_arch = "wasm32")))]
    parallel_forest: Option<Box<transform_system::parallel::ForestCache>>,
}

impl TransformUpdateState {
    fn new() -> Self {
        Self {
            full_traversal_required: true,
            observed_nodes_storage_generation: SceneStorageStamp::default(),
            dirty_roots: Vec::new(),
            dirty_root_set: FxHashSet::default(),
            settle_roots: Vec::new(),
            settle_root_set: FxHashSet::default(),
            settle_full_traversal: false,
            update_stack: Vec::with_capacity(64),
            settle_stack: Vec::with_capacity(64),
            #[cfg(all(feature = "parallel_transforms", not(target_arch = "wasm32")))]
            parallel_forest: None,
        }
    }

    fn mark_dirty_root(&mut self, nodes: &SlotMap<NodeHandle, Node>, handle: NodeHandle) {
        if self.full_traversal_required || !nodes.contains_key(handle) {
            return;
        }
        if self.dirty_root_set.insert(handle) {
            self.dirty_roots.push(handle);
        }
    }

    /// Reduce O(1)-collected exact dirty nodes to disjoint subtree roots.
    ///
    /// Maintaining the minimum set during every mutation makes k independent
    /// roots perform k² pairwise ancestry checks.  This single retained pass
    /// follows only parent links, making flat animation O(k) and general work
    /// O(k * hierarchy depth).
    fn coalesce_dirty_roots(&mut self, nodes: &SlotMap<NodeHandle, Node>) -> (usize, usize) {
        let examined = self.dirty_roots.len();
        if examined == 0 || self.full_traversal_required {
            return (examined, 0);
        }

        let mut parent_links_examined = 0usize;
        let mut write = 0usize;
        let mut hierarchy_drifted = false;
        for read in 0..self.dirty_roots.len() {
            let handle = self.dirty_roots[read];
            let mut ancestor = nodes.get(handle).and_then(Node::parent);
            let mut remaining = nodes.len().saturating_add(1);
            let mut covered = false;
            while let Some(parent) = ancestor {
                if remaining == 0 {
                    hierarchy_drifted = true;
                    break;
                }
                remaining -= 1;
                parent_links_examined = parent_links_examined.saturating_add(1);
                if self.dirty_root_set.contains(&parent) {
                    covered = true;
                    break;
                }
                ancestor = nodes.get(parent).and_then(Node::parent);
            }
            if hierarchy_drifted {
                break;
            }
            if !covered {
                self.dirty_roots[write] = handle;
                write += 1;
            }
        }

        if hierarchy_drifted {
            self.full_traversal_required = true;
            return (examined, parent_links_examined);
        }
        self.dirty_roots.truncate(write);
        // Settlement tests subtree coverage. Every discarded candidate still
        // belongs to a retained root, so the original index answers it exactly.
        // Both collections are cleared after propagation.
        (examined, parent_links_examined)
    }

    /// Compact pending settlement once at its simulation boundary. Behavior
    /// queries only append exact roots, so each query's work is independent of
    /// all earlier queries in the same tick.
    fn coalesce_settle_roots(&mut self, nodes: &SlotMap<NodeHandle, Node>) {
        let mut write = 0usize;
        for read in 0..self.settle_roots.len() {
            let root = self.settle_roots[read];
            if !nodes.contains_key(root) {
                continue;
            }
            let mut current = Some(root);
            let mut remaining = nodes.len().saturating_add(1);
            let mut covered = false;
            while let Some(handle) = current {
                // Dirty subtrees latch previous values while updating. A
                // settle parent still remains when only its child is dirty.
                if self.dirty_root_set.contains(&handle)
                    || (handle != root && self.settle_root_set.contains(&handle))
                {
                    covered = true;
                    break;
                }
                if remaining == 0 {
                    self.clear_settle_roots();
                    self.settle_full_traversal = true;
                    return;
                }
                remaining -= 1;
                current = nodes.get(handle).and_then(Node::parent);
            }
            if !covered {
                self.settle_roots[write] = root;
                write += 1;
            }
        }
        self.settle_roots.truncate(write);
        self.settle_root_set.clear();
        self.settle_root_set
            .extend(self.settle_roots.iter().copied());
    }

    fn remove_handle(&mut self, handle: NodeHandle) {
        if self.dirty_root_set.remove(&handle)
            && let Some(index) = self.dirty_roots.iter().position(|&root| root == handle)
        {
            self.dirty_roots.swap_remove(index);
        }
        if self.settle_root_set.remove(&handle) {
            self.settle_roots.retain(|&root| root != handle);
        }
    }

    fn clear_dirty_roots(&mut self) {
        self.dirty_roots.clear();
        self.dirty_root_set.clear();
    }

    fn clear_settle_roots(&mut self) {
        self.settle_roots.clear();
        self.settle_root_set.clear();
    }

    fn finish_dirty_update(&mut self, schedule_settle: bool) {
        self.clear_settle_roots();
        if schedule_settle {
            self.settle_roots.extend_from_slice(&self.dirty_roots);
            self.settle_root_set
                .extend(self.dirty_roots.iter().copied());
        }
        self.clear_dirty_roots();
    }

    /// Finish an extraction-boundary update without consuming settlement
    /// owed by an earlier simulation update in the same renderer frame.
    fn finish_dirty_update_preserving_settles(&mut self, schedule_settle: bool) {
        if schedule_settle {
            // Keep unattached roots even when a full settlement is pending:
            // traversing root_nodes cannot reach those explicit subjects.
            for &dirty_root in &self.dirty_roots {
                if self.settle_root_set.insert(dirty_root) {
                    self.settle_roots.push(dirty_root);
                }
            }
        }
        self.clear_dirty_roots();
    }

    fn estimated_retained_bytes(&self) -> usize {
        let handles = self
            .dirty_roots
            .capacity()
            .saturating_add(self.settle_roots.capacity())
            .saturating_add(self.settle_stack.capacity())
            .saturating_mul(std::mem::size_of::<NodeHandle>());
        let dirty_index = self
            .dirty_root_set
            .capacity()
            .saturating_add(self.settle_root_set.capacity())
            .saturating_mul(std::mem::size_of::<NodeHandle>());
        let update_stack = self
            .update_stack
            .capacity()
            .saturating_mul(std::mem::size_of::<(NodeHandle, Affine3A, bool)>());
        let bytes = handles
            .saturating_add(dirty_index)
            .saturating_add(update_stack);
        #[cfg(all(feature = "parallel_transforms", not(target_arch = "wasm32")))]
        let bytes = bytes.saturating_add(
            self.parallel_forest
                .as_ref()
                .map_or(0, |f| f.retained_bytes()),
        );
        bytes
    }

    fn trim_idle_capacity(&mut self) -> bool {
        if self.full_traversal_required
            || self.settle_full_traversal
            || !self.dirty_roots.is_empty()
            || !self.settle_roots.is_empty()
        {
            return false;
        }
        let before = self.estimated_retained_bytes();
        self.dirty_roots.shrink_to(64);
        self.dirty_root_set.shrink_to(64);
        self.settle_roots.shrink_to(64);
        self.settle_root_set.shrink_to(64);
        self.update_stack.shrink_to(64);
        self.settle_stack.shrink_to(64);
        #[cfg(all(feature = "parallel_transforms", not(target_arch = "wasm32")))]
        {
            self.parallel_forest = None;
        }
        self.estimated_retained_bytes() < before
    }
}

/// Pending current-pose work survives intermediate transform flushes. Raw
/// public storage edits additionally invalidate the corresponding input stamps.
/// Pose updates and frame publication share the cached binding layout.
/// Transforms and joint palettes can change without invalidating that layout.
#[derive(Default)]
struct RenderPreparationState {
    skeletons_dirty: bool,
    morph_dirty: bool,
    prepared_skeleton_inputs: [SceneStorageStamp; 3],
    prepared_morph_inputs: [SceneStorageStamp; 4],
    skin_layout: SkinBindingLayout,
    #[cfg(test)]
    skeleton_passes: u64,
    #[cfg(test)]
    morph_passes: u64,
}

#[derive(Default)]
struct SkinBindingLayout {
    inputs: Option<[SceneStorageStamp; 3]>,
    palettes: Vec<(SkeletonKey, PaletteBinding)>,
    palettes_by_node: FxHashMap<NodeHandle, Vec<usize>>,
    meshes_by_root: FxHashMap<NodeHandle, Vec<NodeHandle>>,
    has_nested_roots: bool,
}

impl SkinBindingLayout {
    fn invalidate_node(&mut self, node: NodeHandle) -> bool {
        let Some(indices) = self.palettes_by_node.get(&node) else {
            return false;
        };
        for &index in indices {
            self.palettes[index].1.prepared_version = None;
        }
        true
    }
}

#[derive(Clone, Copy)]
struct PaletteBinding {
    // None until the bound mesh and all joints have been evaluated. Also
    // detect writes through the public joint buffer's interior-mutable API.
    prepared_version: Option<u64>,
    node: NodeHandle,
    mode: BindMode,
    bind_matrix_inv: Affine3A,
}

/// The scene graph container.
///
/// Scene is the pure data layer that stores scene graph hierarchy and component data.
/// Uses `SlotMap` + `SecondaryMap` for high-performance component-based storage.
///
/// # Storage Layout
///
/// - `nodes`: Core node data (hierarchy and transforms) using `SlotMap`
/// - Dense components (names, meshes): Use `SecondaryMap`
/// - Sparse components (cameras, lights, skins): Use `SparseSecondaryMap`
///
/// # Access semantics
///
/// - noun accessors such as [`Scene::node`] and [`Scene::mesh`] are read-only;
/// - `*_mut` accessors return escaping mutable references and conservatively
///   invalidate any persistent render domain owned by that component;
/// - `edit_*` APIs provide narrow, change-detected transactions and should be
///   preferred in per-frame hot paths.
///
/// # Example
///
/// ```rust,ignore
/// let mut scene = Scene::new();
///
/// // Create nodes
/// let root = scene.create_node_with_name("Root");
/// let child = scene.create_node_with_name("Child");
/// scene.attach(child, root);
///
/// // Add mesh component
/// scene.set_mesh(child, Mesh::new(geometry, material));
/// ```
pub struct Scene {
    pub(crate) world_origin: crate::WorldOrigin,
    pub(crate) world_origin_initialized: bool,
    /// Unique scene identifier (assigned automatically, read-only)
    id: u32,
    lifetime: Arc<()>,
    /// Publication identity is independent of mutation and simulation clocks.
    published_frame_sequence: u64,

    // === Core Node Storage ===
    /// Low-level node storage retained as a fail-closed extension boundary.
    ///
    /// Prefer [`Scene::node`], [`Scene::node_mut`], or [`Scene::edit_node`].
    /// Direct mutable access is detected and forces a conservative RenderWorld
    /// rebuild.
    #[doc(hidden)]
    pub nodes: SceneStorage<SlotMap<NodeHandle, Node>>,
    /// Root-level nodes (no parent)
    root_nodes: Vec<NodeHandle>,

    // === Dense Components (most nodes have these) ===
    /// Node names - almost all nodes have a name
    pub names: SecondaryMap<NodeHandle, Cow<'static, str>>,

    // === Sparse Components (only some nodes have these) ===
    /// Low-level mesh storage. Prefer [`Scene::mesh`] and [`Scene::mesh_mut`].
    /// Direct mutable access forces a conservative RenderWorld rebuild.
    pub meshes: SceneStorage<SparseSecondaryMap<NodeHandle, Mesh, FxBuildHasher>>,
    /// Camera components stored directly on nodes
    pub cameras: SparseSecondaryMap<NodeHandle, Camera>,
    /// Light components stored directly on nodes
    pub lights: SparseSecondaryMap<NodeHandle, Light>,
    /// Low-level skeletal skin bindings. Direct mutable access forces a
    /// conservative RenderWorld rebuild.
    pub skins: SceneStorage<SparseSecondaryMap<NodeHandle, SkinBinding>>,
    /// Low-level morph target weights. Prefer [`Scene::morph_weights`] and
    /// [`Scene::morph_weights_mut`]. Direct mutable access forces a conservative
    /// RenderWorld rebuild.
    pub morph_weights: SceneStorage<SparseSecondaryMap<NodeHandle, Vec<f32>>>,
    /// Animation mixer components (sparse, only character roots have animations)
    pub animation_mixers: SparseSecondaryMap<NodeHandle, AnimationMixer, FxBuildHasher>,
    /// Allow ordinary mixers to sample on the current Rayon pool when enough
    /// pose work is available, then apply their poses in scene iteration order.
    /// Defaults to serial evaluation. Sequence evaluation and behavior callbacks
    /// remain on the world thread.
    #[cfg(all(feature = "parallel_animation", not(target_arch = "wasm32")))]
    pub parallel_animation_sampling: bool,
    /// Update sufficiently dense forests of disjoint dirty subtrees on the current
    /// Rayon pool. Small or sparse updates use the ordinary incremental traversal.
    /// Independent of animation sampling. Defaults to false.
    #[cfg(all(feature = "parallel_transforms", not(target_arch = "wasm32")))]
    pub parallel_world_transforms: bool,
    /// Authored scene schedules. Re-select after modifying the active definition.
    pub animation_sequences: std::collections::BTreeMap<String, crate::AnimationSequence>,
    pub(crate) sequence_playback: Option<crate::sequence::SequencePlayback>,
    /// Rest pose transforms recorded before animation takes over.
    /// Used to restore nodes when animations stop or blend with weight < 1.0.
    pub rest_transforms: SparseSecondaryMap<NodeHandle, Transform>,
    /// Authored neutral morph weights, independent of currently sampled poses.
    pub rest_morph_weights: SparseSecondaryMap<NodeHandle, Vec<f32>>,
    /// Low-level split-primitive tags. Direct mutable access forces a
    /// conservative RenderWorld rebuild.
    pub split_primitive_tags: SceneStorage<SparseSecondaryMap<NodeHandle, SplitPrimitiveTag>>,
    #[cfg(feature = "3dgs")]
    /// Low-level Gaussian splatting instances. Prefer
    /// [`Scene::gaussian_instance`] and [`Scene::edit_gaussian_presentation`].
    /// Direct mutable access forces a conservative RenderWorld rebuild.
    pub gaussian_instances: SceneStorage<SparseSecondaryMap<NodeHandle, GaussianInstance>>,
    /// Authored terrain instances. Direct storage writes trigger a conservative rebuild.
    #[cfg(feature = "terrain")]
    pub terrain_instances: SceneStorage<SparseSecondaryMap<NodeHandle, TerrainInstance>>,
    /// Generated subtree roots, associated with their authored terrain owner.
    #[cfg(feature = "terrain")]
    terrain_generated_owners: SparseSecondaryMap<NodeHandle, NodeHandle>,
    /// Camera-facing annotation and point-of-interest batches.  They bypass
    /// the persistent mesh RenderWorld and are consumed as a small dynamic
    /// overlay at the current camera extraction boundary.
    world_marker_batches: Arc<Vec<WorldMarkerBatch>>,
    /// Always-visible editing helpers, independent of mesh/Gaussian assets
    /// and the persistent RenderWorld. Rendered only on the presentation branch.
    helper_batches: Arc<Vec<HelperBatch>>,
    // === Resource Pools (only truly shared resources) ===
    /// Low-level shared skeleton pool. Direct mutable access forces a
    /// conservative RenderWorld rebuild.
    pub skeleton_pool: SceneStorage<SlotMap<SkeletonKey, Skeleton>>,

    // === Environment and Global Settings ===
    /// Scene environment settings (skybox, IBL)
    pub environment: Environment,
    /// Tone mapping settings (exposure, mode)
    pub tone_mapping: ToneMappingSettings,
    /// Bloom post-processing settings
    pub bloom: BloomSettings,
    /// Optional selection outlines, independent of HDR and scene materials.
    pub outline: crate::OutlineSettings,
    /// SSAO (Screen Space Ambient Occlusion) settings
    pub ssao: SsaoSettings,
    /// SSGI (Screen Space Global Illumination) settings
    pub ssgi: SsgiSettings,
    /// SSR (Screen Space Reflections) tuning settings
    pub ssr: SsrSettings,
    /// SSSS (Screen Space Subsurface Scattering) settings
    pub ssss: SsssSettings,
    /// Background rendering settings (mode + skybox uniform buffer)
    pub background: BackgroundSettings,
    /// Currently active camera for rendering
    pub active_camera: Option<NodeHandle>,

    shader_defines: ShaderDefines,

    last_env_version: u64,

    mutation_journal: SceneMutationJournal,
    node_visibility_journal: NodeVisibilityJournal,
    render_frontend_idle_acknowledgements: u16,

    transform_update_state: TransformUpdateState,
    pending_render_transform_update_stats: transform_system::TransformUpdateStats,
    last_transform_update_stats: transform_system::TransformUpdateStats,
    render_preparation: RenderPreparationState,

    // === Scene Logic System ===
    pub(crate) behaviors: crate::behavior::BehaviorStorage,
    #[cfg(feature = "scene_bench_support")]
    latest_scene_update_timings: Option<SceneUpdateTimings>,
    #[cfg(feature = "scene_bench_support")]
    bench_update_count: u64,
    #[cfg(feature = "scene_bench_support")]
    bench_behavior_classes: Option<[BehaviorClassTiming; 16]>,
}

impl Default for Scene {
    fn default() -> Self {
        Self::new()
    }
}

impl Scene {
    pub fn new() -> Self {
        let id = myth_core::atomic_try_update!(
            NEXT_SCENE_ID,
            Ordering::Relaxed,
            Ordering::Relaxed,
            |id| id.checked_add(1)
        )
        .expect("Scene identity space exhausted");
        Self {
            id,
            lifetime: Arc::new(()),
            world_origin: crate::WorldOrigin::default(),
            world_origin_initialized: false,
            published_frame_sequence: 0,

            nodes: SceneStorage::new(SlotMap::with_key(), id),
            root_nodes: Vec::new(),

            // Dense components
            names: SecondaryMap::new(),

            // Sparse components (direct storage)
            meshes: SceneStorage::new(SparseSecondaryMap::with_hasher(FxBuildHasher), id),
            cameras: SparseSecondaryMap::new(),
            lights: SparseSecondaryMap::new(),
            skins: SceneStorage::new(SparseSecondaryMap::new(), id),
            morph_weights: SceneStorage::new(SparseSecondaryMap::new(), id),
            animation_mixers: SparseSecondaryMap::with_hasher(FxBuildHasher),
            #[cfg(all(feature = "parallel_animation", not(target_arch = "wasm32")))]
            parallel_animation_sampling: false,
            #[cfg(all(feature = "parallel_transforms", not(target_arch = "wasm32")))]
            parallel_world_transforms: false,
            animation_sequences: std::collections::BTreeMap::new(),
            sequence_playback: None,
            rest_transforms: SparseSecondaryMap::new(),
            rest_morph_weights: SparseSecondaryMap::new(),

            split_primitive_tags: SceneStorage::new(SparseSecondaryMap::new(), id),
            #[cfg(feature = "3dgs")]
            gaussian_instances: SceneStorage::new(SparseSecondaryMap::new(), id),
            #[cfg(feature = "terrain")]
            terrain_instances: SceneStorage::new(SparseSecondaryMap::new(), id),
            #[cfg(feature = "terrain")]
            terrain_generated_owners: SparseSecondaryMap::new(),
            world_marker_batches: Arc::default(),
            helper_batches: Arc::default(),

            // Resource pools (only truly shared resources)
            skeleton_pool: SceneStorage::new(SlotMap::with_key(), id),

            environment: Environment::new(),
            tone_mapping: ToneMappingSettings::default(),
            bloom: BloomSettings::default(),
            outline: crate::OutlineSettings::default(),
            ssao: SsaoSettings::default(),
            ssgi: SsgiSettings::default(),
            ssr: SsrSettings::default(),
            ssss: SsssSettings::default(),
            background: BackgroundSettings::default(),

            active_camera: None,

            shader_defines: ShaderDefines::default(),
            last_env_version: 0,

            mutation_journal: SceneMutationJournal::new(id),
            node_visibility_journal: NodeVisibilityJournal::default(),
            render_frontend_idle_acknowledgements: 0,
            transform_update_state: TransformUpdateState::new(),
            pending_render_transform_update_stats: transform_system::TransformUpdateStats::default(
            ),
            last_transform_update_stats: transform_system::TransformUpdateStats::default(),
            render_preparation: RenderPreparationState::default(),

            behaviors: crate::behavior::BehaviorStorage::default(),
            #[cfg(feature = "scene_bench_support")]
            latest_scene_update_timings: None,
            #[cfg(feature = "scene_bench_support")]
            bench_update_count: 0,
            #[cfg(feature = "scene_bench_support")]
            bench_behavior_classes: None,
        }
    }

    // ========================================================================
    // Accessors
    // ========================================================================

    /// Retained native world-marker batches rendered for this scene.
    #[inline]
    #[must_use]
    pub fn world_marker_batches(&self) -> &[WorldMarkerBatch] {
        &self.world_marker_batches
    }

    /// Retain this publication's marker data while the scene continues updating.
    pub fn published_world_marker_batches(&self) -> Option<Arc<Vec<WorldMarkerBatch>>> {
        (!self.world_marker_batches.is_empty()).then(|| Arc::clone(&self.world_marker_batches))
    }

    /// Atomically replaces all native world-marker batches.
    pub fn replace_world_marker_batches(&mut self, batches: Vec<WorldMarkerBatch>) {
        self.world_marker_batches = Arc::new(batches);
    }

    /// Applies a scoped edit to the native world-marker batches.
    pub fn edit_world_marker_batches<R>(
        &mut self,
        edit: impl FnOnce(&mut Vec<WorldMarkerBatch>) -> R,
    ) -> R {
        edit(Arc::make_mut(&mut self.world_marker_batches))
    }

    /// Removes every native world marker from the scene while preserving the
    /// allocations of unrelated scene domains.
    pub fn clear_world_marker_batches(&mut self) {
        if let Some(batches) = Arc::get_mut(&mut self.world_marker_batches) {
            batches.clear();
        } else {
            self.world_marker_batches = Arc::default();
        }
    }

    /// Retained native editing helpers, drawn after post-processing using the
    /// current unjittered camera and physical-pixel viewport.
    ///
    /// Helpers are always visible: neither meshes nor transparent Gaussians
    /// occlude them. They do not write scene depth or temporal history. The
    /// one-shot `Renderer::request_frame_readback` branch excludes helpers;
    /// direct headless `Renderer::readback_pixels` includes the presentation
    /// overlay, so omit/disable helpers when using that API for clean export.
    #[inline]
    #[must_use]
    pub fn helper_batches(&self) -> &[HelperBatch] {
        &self.helper_batches
    }

    /// Retain this publication's editing helpers while the scene continues updating.
    pub fn published_helper_batches(&self) -> Option<Arc<Vec<HelperBatch>>> {
        (!self.helper_batches.is_empty()).then(|| Arc::clone(&self.helper_batches))
    }

    /// Replaces every native helper batch without invalidating scene assets
    /// or the persistent mesh RenderWorld.
    pub fn replace_helper_batches(&mut self, batches: Vec<HelperBatch>) {
        self.helper_batches = Arc::new(batches);
    }

    /// Applies a scoped edit to the retained native editing helpers.
    pub fn edit_helper_batches<R>(&mut self, edit: impl FnOnce(&mut Vec<HelperBatch>) -> R) -> R {
        edit(Arc::make_mut(&mut self.helper_batches))
    }

    /// Removes all native editing helpers while retaining the batch capacity.
    pub fn clear_helper_batches(&mut self) {
        if let Some(batches) = Arc::get_mut(&mut self.helper_batches) {
            batches.clear();
        } else {
            self.helper_batches = Arc::default();
        }
    }

    /// Returns the unique scene identifier.
    #[inline]
    #[must_use]
    pub fn id(&self) -> u32 {
        self.id
    }

    /// Lets scene-keyed caches expire when the authoring scene is dropped.
    pub fn lifetime(&self) -> std::sync::Weak<()> {
        Arc::downgrade(&self.lifetime)
    }

    /// Returns the render-relevant mutations not yet acknowledged by the
    /// persistent render-world consumer.
    ///
    /// A batch remains valid until the next mutable access to the scene. The
    /// cursor may be acknowledged after the batch borrow ends; mutations newer
    /// than that cursor remain pending.
    #[inline]
    #[must_use]
    pub fn render_mutations(&self) -> SceneMutationBatch<'_> {
        self.mutation_journal.batch(self.storage_generations())
    }

    /// Captures the node-visibility frontier independently of render consumers.
    /// This is not proof that a caller's cached node state is current.
    #[inline]
    #[must_use]
    pub fn node_visibility_cursor(&self) -> NodeVisibilityCursor {
        self.node_visibility_journal
            .cursor(self.id, self.nodes.external_mutation_generation())
    }

    /// Reads retained potential visibility changes after `previous` in O(new
    /// events). Raw storage edits, foreign/future cursors and expired history
    /// require a full scan. Queries do not acknowledge or consume any history.
    /// A later scene write requires another query before reusing derived state.
    #[inline]
    #[must_use]
    pub fn node_visibility_changes_since(
        &self,
        previous: NodeVisibilityCursor,
    ) -> NodeVisibilityChanges<'_> {
        self.node_visibility_journal.changes_since(
            self.id,
            self.nodes.external_mutation_generation(),
            previous,
        )
    }

    /// Publishes a read-only rendering boundary for any number of views.
    ///
    /// Flushes late world-transform and derived current-pose edits once, then
    /// prevents mutable scene access until the returned frame is dropped. The
    /// frame borrows existing storage rather than cloning nodes, components or
    /// the mutation journal.
    /// Releasing it acknowledges its CPU mutation frontier, independently of
    /// whether any view submitted GPU work.
    ///
    /// This does not run simulation or advance animation. Skeleton and Morph
    /// preparation runs only when its inputs have changed since [`Self::update`]
    /// or [`Self::prepare_render`]/[`Self::flush_render_state`]; already-prepared
    /// state is reused with O(1) checks. A paused scene can render the same
    /// publication repeatedly without
    /// advancing its state or recomputing its pose for each view.
    #[inline]
    pub fn publish_frame(&mut self) -> crate::SceneFrame<'_> {
        #[cfg(all(feature = "frame_timeline", not(target_arch = "wasm32")))]
        let keys = FrameKeys {
            scene: Some(self.id()),
            publication: self.published_frame_sequence.checked_add(1),
            ..FrameKeys::default()
        };
        #[cfg(all(feature = "frame_timeline", not(target_arch = "wasm32")))]
        frame_timeline::mark(keys, "publication_begin", "");
        self.flush_render_state();
        self.refresh_skin_layout();
        self.world_origin_initialized = true;
        self.published_frame_sequence = self
            .published_frame_sequence
            .checked_add(1)
            .expect("Scene frame publication sequence exhausted");
        let publication = self.published_frame_sequence;
        let frame = crate::SceneFrame::new(self, publication);
        #[cfg(all(feature = "frame_timeline", not(target_arch = "wasm32")))]
        if frame_timeline::enabled() {
            // Borrow retained mutation metadata only. These counts describe the
            // journal since acknowledgement, including its full-rebuild fallback.
            let batch = frame.mutations();
            frame_timeline::mark(
                keys,
                "publication_end",
                format_args!(
                    "entries={}|sequence={}|topology_epoch={}|full={}|overflow={}|untracked={}",
                    batch.entries.len(),
                    batch.cursor.sequence(),
                    batch.topology_epoch,
                    batch.requires_full_rebuild,
                    batch.overflowed,
                    batch.untracked_storage_mutation,
                ),
            );
        }
        frame
    }

    /// Acknowledges the CPU-derived state captured through `cursor`.
    ///
    /// Returns `false` for a cursor from another scene or from the future.
    /// This acknowledgement is intentionally independent of submitted-frame
    /// temporal history.
    #[inline]
    pub fn acknowledge_render_mutations(&mut self, cursor: SceneMutationCursor) -> bool {
        let current_storage_generations = self.storage_generations();
        let was_non_idle = {
            let batch = self.mutation_journal.batch(current_storage_generations);
            batch.requires_full_rebuild || !batch.entries.is_empty()
        };
        let acknowledged = self
            .mutation_journal
            .acknowledge(cursor, current_storage_generations);
        if !acknowledged || was_non_idle {
            self.render_frontend_idle_acknowledgements = 0;
            return acknowledged;
        }

        self.render_frontend_idle_acknowledgements =
            self.render_frontend_idle_acknowledgements.saturating_add(1);
        if self.render_frontend_idle_acknowledgements
            >= SCENE_FRONTEND_AUTO_TRIM_IDLE_ACKNOWLEDGEMENTS
        {
            self.mutation_journal.trim_idle_capacity();
            self.transform_update_state.trim_idle_capacity();
            self.render_frontend_idle_acknowledgements = 0;
        }
        true
    }

    /// Conservatively invalidates the incremental render-world authority.
    /// The next consumer must perform a full rebuild.
    #[inline]
    pub fn invalidate_render_mutation_authority(&mut self) {
        self.render_frontend_idle_acknowledgements = 0;
        self.mutation_journal
            .force_full_rebuild(SceneFullRebuildReasons::EXPLICIT);
    }

    /// Returns the retained-capacity ledger for the scene mutation journal.
    #[inline]
    #[must_use]
    pub fn render_mutation_journal_stats(&self) -> SceneMutationJournalStats {
        self.mutation_journal.stats()
    }

    /// Explicit non-hot-path maintenance hook for releasing a historical
    /// mutation high-water mark. Trimming is refused while work is pending.
    #[inline]
    pub fn trim_render_mutation_journal(&mut self) -> bool {
        let batch = self.render_mutations();
        if batch.requires_full_rebuild || !batch.entries.is_empty() {
            return false;
        }
        self.mutation_journal.trim_idle_capacity()
    }

    fn storage_generations(&self) -> SceneStorageGenerations {
        SceneStorageGenerations {
            nodes: self.nodes.external_mutation_generation(),
            meshes: self.meshes.external_mutation_generation(),
            skeletons: self.skeleton_pool.external_mutation_generation(),
            skins: self.skins.external_mutation_generation(),
            morph_weights: self.morph_weights.external_mutation_generation(),
            split_primitive_tags: self.split_primitive_tags.external_mutation_generation(),
            #[cfg(feature = "3dgs")]
            gaussian_instances: self.gaussian_instances.external_mutation_generation(),
            #[cfg(feature = "terrain")]
            terrain_instances: self.terrain_instances.external_mutation_generation(),
        }
    }

    #[inline]
    fn record_render_mutation(&mut self, node: NodeHandle, flags: SceneMutationFlags) {
        self.render_frontend_idle_acknowledgements = 0;
        if flags.intersects(SceneMutationFlags::ADDED | SceneMutationFlags::REMOVED) {
            self.node_visibility_journal.record(node);
        }
        // Raw skin storage may already contain a binding for a newly created
        // handle. That binding becomes eligible for last-live selection now.
        if flags.contains(SceneMutationFlags::ADDED) && self.skins.contains_key(node) {
            self.render_preparation.skin_layout.inputs = None;
        }
        if flags.contains(SceneMutationFlags::TOPOLOGY) {
            self.render_preparation.skin_layout.invalidate_node(node);
            #[cfg(all(feature = "parallel_transforms", not(target_arch = "wasm32")))]
            {
                self.transform_update_state.parallel_forest = None;
            }
            self.render_preparation.skeletons_dirty = true;
            self.render_preparation.morph_dirty = true;
        }
        if flags.intersects(SceneMutationFlags::TRANSFORM | SceneMutationFlags::TOPOLOGY) {
            self.transform_update_state
                .mark_dirty_root(self.nodes.inner(), node);
        }
        self.mutation_journal.record(node, flags);
    }

    /// Returns a read-only slice of root-level node handles.
    #[inline]
    #[must_use]
    pub fn root_nodes(&self) -> &[NodeHandle] {
        &self.root_nodes
    }

    /// Registers a node as a root-level node (no parent).
    pub fn push_root_node(&mut self, handle: NodeHandle) {
        self.root_nodes.push(handle);
        self.record_render_mutation(
            handle,
            SceneMutationFlags::TOPOLOGY
                | SceneMutationFlags::TRANSFORM
                | SceneMutationFlags::RENDERABLE,
        );
    }

    /// Returns a read-only reference to the node storage.
    #[inline]
    #[must_use]
    pub fn nodes(&self) -> &SlotMap<NodeHandle, Node> {
        self.nodes.inner()
    }

    // ========================================================================
    // Node Management API
    // ========================================================================

    /// Creates a new node and returns its handle.
    pub fn create_node(&mut self) -> NodeHandle {
        let handle = self.nodes.inner_mut_for(self.id).insert(Node::new());
        self.record_render_mutation(
            handle,
            SceneMutationFlags::TOPOLOGY | SceneMutationFlags::ADDED,
        );
        handle
    }

    /// Creates a new node with a name.
    pub fn create_node_with_name(&mut self, name: &str) -> NodeHandle {
        let handle = self.nodes.inner_mut_for(self.id).insert(Node::new());
        self.names.insert(handle, Cow::Owned(name.to_string()));
        self.record_render_mutation(
            handle,
            SceneMutationFlags::TOPOLOGY | SceneMutationFlags::ADDED,
        );
        handle
    }

    /// Adds a node to the scene (defaults to root level).
    pub fn add_node(&mut self, mut node: Node) -> NodeHandle {
        node.parent = None;
        node.take_untracked_hierarchy_mutation();
        let handle = self.nodes.inner_mut_for(self.id).insert(node);
        self.root_nodes.push(handle);
        self.record_render_mutation(
            handle,
            SceneMutationFlags::TOPOLOGY
                | SceneMutationFlags::TRANSFORM
                | SceneMutationFlags::RENDERABLE
                | SceneMutationFlags::ADDED,
        );
        handle
    }

    /// Adds a node as a child of the specified parent.
    pub fn add_to_parent(&mut self, mut child: Node, parent_handle: NodeHandle) -> NodeHandle {
        child.parent = Some(parent_handle);
        child.take_untracked_hierarchy_mutation();
        let handle = self.nodes.inner_mut_for(self.id).insert(child);

        // Establish parent-child relationship
        if let Some(parent) = self.nodes.inner_mut_for(self.id).get_mut(parent_handle) {
            parent.children.push(handle);
        }
        self.record_render_mutation(
            handle,
            SceneMutationFlags::TOPOLOGY
                | SceneMutationFlags::TRANSFORM
                | SceneMutationFlags::RENDERABLE
                | SceneMutationFlags::ADDED,
        );

        handle
    }

    /// Removes a node and all its descendants recursively.
    pub fn remove_node(&mut self, handle: NodeHandle) {
        #[cfg(not(feature = "terrain"))]
        self.remove_nodes(&[handle]);
        #[cfg(feature = "terrain")]
        {
            // Legacy terrain teardown stops detached generated subtrees while
            // their authored owner still exists. Capture the authored subtree
            // first: those callbacks may themselves edit the live hierarchy.
            let mut to_remove = Vec::new();
            let mut removed = FxHashSet::default();
            let mut pending = vec![handle];
            while let Some(node) = pending.pop() {
                if !removed.insert(node) {
                    continue;
                }
                to_remove.push(node);
                if let Some(value) = self.nodes.get(node) {
                    pending.extend(value.children.iter().rev().copied());
                }
            }
            let generated: Vec<_> = self
                .terrain_generated_owners
                .iter()
                .filter_map(|(node, owner)| {
                    (removed.contains(owner) && !removed.contains(&node)).then_some(node)
                })
                .collect();
            for node in generated {
                if self.node(node).is_some() {
                    self.remove_node(node);
                }
            }
            self.remove_collected_nodes(&to_remove, &removed);
        }
    }

    /// Removes a forest atomically, including overlapping or repeated roots.
    /// All selected nodes are gone before owned behaviors stop in registry order.
    pub fn remove_nodes(&mut self, roots: &[NodeHandle]) {
        if roots.is_empty() {
            return;
        }
        let mut to_remove = Vec::new();
        let mut removed = FxHashSet::default();
        let mut pending: Vec<_> = roots.iter().rev().copied().collect();
        #[cfg(feature = "terrain")]
        let mut generated = {
            let mut generated = FxHashMap::<NodeHandle, Vec<NodeHandle>>::default();
            for (node, owner) in &self.terrain_generated_owners {
                if self.nodes.contains_key(node) {
                    generated.entry(*owner).or_default().push(node);
                }
            }
            generated
        };
        while let Some(handle) = pending.pop() {
            if !removed.insert(handle) {
                continue;
            }
            to_remove.push(handle);
            if let Some(node) = self.nodes.get(handle) {
                pending.extend(node.children.iter().rev().copied());
            }
            // Runtime ownership survives reparenting and can itself own more
            // generated subtrees. Expand that closure without rescanning owners.
            #[cfg(feature = "terrain")]
            if let Some(owned) = generated.remove(&handle) {
                pending.extend(owned.into_iter().rev());
            }
        }
        self.remove_collected_nodes(&to_remove, &removed);
    }

    fn remove_collected_nodes(
        &mut self,
        to_remove: &[NodeHandle],
        removed: &FxHashSet<NodeHandle>,
    ) {
        let parents: FxHashSet<_> = to_remove
            .iter()
            .filter_map(|handle| {
                self.nodes
                    .get(*handle)
                    .and_then(|node| node.parent)
                    .filter(|parent| !removed.contains(parent))
            })
            .collect();
        for parent in parents {
            if let Some(parent) = self.nodes.inner_mut_for(self.id).get_mut(parent) {
                parent.children.retain(|child| !removed.contains(child));
            }
        }
        self.root_nodes.retain(|handle| !removed.contains(handle));
        self.active_camera = self
            .active_camera
            .filter(|handle| !removed.contains(handle));

        for &node_handle in to_remove {
            #[cfg(feature = "terrain")]
            {
                self.terrain_instances
                    .inner_mut_for(self.id)
                    .remove(node_handle);
                self.terrain_generated_owners.remove(node_handle);
            }
            self.transform_update_state.remove_handle(node_handle);
            self.meshes.inner_mut_for(self.id).remove(node_handle);
            self.cameras.remove(node_handle);
            self.lights.remove(node_handle);
            if self
                .skins
                .inner_mut_for(self.id)
                .remove(node_handle)
                .is_some()
            {
                self.render_preparation.skin_layout.inputs = None;
            }
            self.morph_weights
                .inner_mut_for(self.id)
                .remove(node_handle);
            self.names.remove(node_handle);
            self.animation_mixers.remove(node_handle);
            self.rest_transforms.remove(node_handle);
            self.rest_morph_weights.remove(node_handle);
            #[cfg(feature = "3dgs")]
            self.gaussian_instances
                .inner_mut_for(self.id)
                .remove(node_handle);
            self.nodes.inner_mut_for(self.id).remove(node_handle);
            self.record_render_mutation(
                node_handle,
                SceneMutationFlags::TOPOLOGY
                    | SceneMutationFlags::RENDERABLE
                    | SceneMutationFlags::REMOVED,
            );
        }
        self.remove_owned_behaviors(removed);
    }

    /// Attaches a node as a child of another (establishes parent-child relationship).
    pub fn attach(&mut self, child_handle: NodeHandle, parent_handle: NodeHandle) {
        if child_handle == parent_handle {
            log::warn!("Cannot attach node to itself!");
            return;
        }
        let Some(child_parent) = self.nodes.get(child_handle).map(Node::parent) else {
            log::error!("Child node not found during attach!");
            return;
        };
        if !self.nodes.contains_key(parent_handle) {
            log::error!("Parent node not found during attach!");
            return;
        }
        if child_parent == Some(parent_handle) {
            return;
        }

        // The new parent must not already live below the child. Validate the
        // complete parent chain before mutating either side so rejected or
        // already-corrupt topology cannot detach a valid subtree halfway.
        let mut ancestor = Some(parent_handle);
        let mut remaining = self.nodes.len().saturating_add(1);
        while let Some(handle) = ancestor {
            if handle == child_handle {
                log::warn!("Cannot attach a node below its own descendant!");
                return;
            }
            if remaining == 0 {
                log::error!("Cannot attach through a cyclic parent chain!");
                return;
            }
            remaining -= 1;
            ancestor = self.nodes.get(handle).and_then(Node::parent);
        }

        // 1. Detach from old parent
        if let Some(old_parent) = child_parent {
            if let Some(parent) = self.nodes.inner_mut_for(self.id).get_mut(old_parent) {
                parent.children.retain(|&h| h != child_handle);
            }
        } else {
            self.root_nodes.retain(|&h| h != child_handle);
        }

        // 2. Attach to new parent
        self.nodes
            .inner_mut_for(self.id)
            .get_mut(parent_handle)
            .expect("validated parent node disappeared")
            .children
            .push(child_handle);

        // 3. Update child
        let child = self
            .nodes
            .inner_mut_for(self.id)
            .get_mut(child_handle)
            .expect("validated child node disappeared");
        child.parent = Some(parent_handle);
        child.transform.mark_dirty();
        self.record_render_mutation(
            child_handle,
            SceneMutationFlags::TOPOLOGY
                | SceneMutationFlags::TRANSFORM
                | SceneMutationFlags::RENDERABLE,
        );
    }

    /// Returns a read-only reference to a node.
    #[inline]
    pub fn node(&self, handle: NodeHandle) -> Option<&Node> {
        self.nodes.get(handle)
    }

    /// Edits a node transform while preserving exact mutation authority.
    ///
    /// Only local TRS participates in change detection. Cached local/world
    /// matrices and compatibility dirty bits remain transform-system details
    /// and cannot create false persistent render-world work.
    pub fn edit_node_transform<R>(
        &mut self,
        handle: NodeHandle,
        edit: impl FnOnce(&mut Transform) -> R,
    ) -> Option<R> {
        let (result, changed) = {
            let node = self.nodes.inner_mut_for(self.id).get_mut(handle)?;
            let mut transaction = TransformEditTransaction::new(&mut node.transform);
            let result = edit(transaction.transform());
            let changed = transaction.commit();
            (result, changed)
        };
        if changed {
            self.record_render_mutation(handle, SceneMutationFlags::TRANSFORM);
        }
        Some(result)
    }

    /// Exact local affine correction for post-animation constraints, including
    /// shear. It preserves authored TRS and participates in normal hierarchy,
    /// skinning, bounds and render mutation tracking. Clear before resampling
    /// a constrained pose; changed TRS also clears the correction automatically.
    pub fn set_node_local_affine_override(
        &mut self,
        handle: NodeHandle,
        matrix: Option<Affine3A>,
    ) -> bool {
        let Some(node) = self.nodes.inner_mut_for(self.id).get_mut(handle) else {
            return false;
        };
        if !node.transform.set_local_affine_override(matrix) {
            return false;
        }
        self.record_render_mutation(handle, SceneMutationFlags::TRANSFORM);
        true
    }

    /// Returns a conservatively tracked mutable reference to a node.
    ///
    /// Because the reference can escape this call, the scene records both a
    /// transform and renderable mutation before returning it. Prefer
    /// [`Scene::edit_node_transform`] or [`Scene::edit_node`] when the edit can
    /// be expressed through their exact mutation boundaries.
    #[inline]
    pub fn node_mut(&mut self, handle: NodeHandle) -> Option<&mut Node> {
        if !self.nodes.contains_key(handle) {
            return None;
        }
        // An escaping mutable reference can change visibility without using
        // the narrow setter. Keep the event even if the caller only edits TRS.
        self.node_visibility_journal.record(handle);
        // An escaping reference can edit the cached world matrix directly.
        self.render_preparation.skeletons_dirty |=
            self.render_preparation.skin_layout.invalidate_node(handle);
        // A whole Node can be replaced through the escaping reference, even
        // without calling one of the low-level hierarchy setters.
        #[cfg(all(feature = "parallel_transforms", not(target_arch = "wasm32")))]
        {
            self.transform_update_state.parallel_forest = None;
        }
        self.record_render_mutation(
            handle,
            SceneMutationFlags::TRANSFORM | SceneMutationFlags::RENDERABLE,
        );
        self.nodes.inner_mut_for(self.id).get_mut(handle)
    }

    /// Writes one transform component through the tracked scene authority.
    ///
    /// These narrow setters deliberately keep the public `node_mut`
    /// compatibility boundary conservative while allowing engine-owned APIs
    /// to avoid manufacturing transform/renderable work for equal values.
    #[inline]
    pub(crate) fn set_node_position_tracked(&mut self, handle: NodeHandle, position: Vec3) -> bool {
        let Some(node) = self.nodes.get(handle) else {
            return false;
        };
        if node.transform.position == position {
            return false;
        }

        self.nodes
            .inner_mut_for(self.id)
            .get_mut(handle)
            .expect("validated scene node disappeared")
            .transform
            .position = position;
        self.record_render_mutation(handle, SceneMutationFlags::TRANSFORM);
        true
    }

    #[inline]
    pub(crate) fn set_node_rotation_tracked(&mut self, handle: NodeHandle, rotation: Quat) -> bool {
        let Some(node) = self.nodes.get(handle) else {
            return false;
        };
        if node.transform.rotation == rotation {
            return false;
        }

        self.nodes
            .inner_mut_for(self.id)
            .get_mut(handle)
            .expect("validated scene node disappeared")
            .transform
            .rotation = rotation;
        self.record_render_mutation(handle, SceneMutationFlags::TRANSFORM);
        true
    }

    #[inline]
    pub(crate) fn set_node_scale_tracked(&mut self, handle: NodeHandle, scale: Vec3) -> bool {
        let Some(node) = self.nodes.get(handle) else {
            return false;
        };
        if node.transform.scale == scale {
            return false;
        }

        self.nodes
            .inner_mut_for(self.id)
            .get_mut(handle)
            .expect("validated scene node disappeared")
            .transform
            .scale = scale;
        self.record_render_mutation(handle, SceneMutationFlags::TRANSFORM);
        true
    }

    #[inline]
    pub(crate) fn set_node_visible_tracked(&mut self, handle: NodeHandle, visible: bool) -> bool {
        let Some(node) = self.nodes.get(handle) else {
            return false;
        };
        if node.visible == visible {
            return false;
        }

        self.node_visibility_journal.record(handle);

        self.nodes
            .inner_mut_for(self.id)
            .get_mut(handle)
            .expect("validated scene node disappeared")
            .visible = visible;
        self.record_render_mutation(handle, SceneMutationFlags::RENDERABLE);
        true
    }

    // ========================================================================
    // Component Management API (ECS-style)
    // ========================================================================

    /// Sets the name for a node.
    pub fn set_name(&mut self, handle: NodeHandle, name: &str) {
        self.names.insert(handle, Cow::Owned(name.to_string()));
    }

    /// Returns the name of a node.
    pub fn name(&self, handle: NodeHandle) -> Option<&str> {
        self.names.get(handle).map(std::convert::AsRef::as_ref)
    }

    /// Attaches or replaces authored terrain metadata. Generated meshes are separate nodes.
    #[cfg(feature = "terrain")]
    pub fn set_terrain_instance(&mut self, handle: NodeHandle, instance: TerrainInstance) {
        if self.node(handle).is_none() {
            return;
        }
        if self
            .terrain_instances
            .get(handle)
            .is_some_and(|old| old.asset != instance.asset)
        {
            self.remove_terrain_generated_nodes(handle);
        }
        self.terrain_instances
            .inner_mut_for(self.id)
            .insert(handle, instance);
        self.record_render_mutation(handle, SceneMutationFlags::RENDERABLE);
    }

    #[cfg(feature = "terrain")]
    #[must_use]
    pub fn terrain_instance(&self, handle: NodeHandle) -> Option<&TerrainInstance> {
        self.terrain_instances.get(handle)
    }

    #[cfg(feature = "terrain")]
    pub fn edit_terrain_instance<R>(
        &mut self,
        handle: NodeHandle,
        edit: impl FnOnce(&mut TerrainInstance) -> R,
    ) -> Option<R> {
        let before = self.terrain_instances.get(handle)?.clone();
        let mut after = before.clone();
        let result = edit(&mut after);
        if before != after {
            self.set_terrain_instance(handle, after);
        }
        Some(result)
    }

    #[cfg(feature = "terrain")]
    /// Creates a named root node with a terrain instance.
    pub fn add_terrain_instance(&mut self, name: &str, instance: TerrainInstance) -> NodeHandle {
        let node = self.create_node_with_name(name);
        self.root_nodes.push(node);
        self.set_terrain_instance(node, instance);
        node
    }

    #[cfg(feature = "terrain")]
    pub fn remove_terrain_instance(&mut self, handle: NodeHandle) -> Option<TerrainInstance> {
        self.remove_terrain_generated_nodes(handle);
        let removed = self.terrain_instances.inner_mut_for(self.id).remove(handle);
        if removed.is_some() {
            self.record_render_mutation(handle, SceneMutationFlags::RENDERABLE);
        }
        removed
    }

    /// Marks a generated subtree as runtime-only. Its root must descend from a
    /// live terrain instance, so the ordinary node lifetime owns its cleanup.
    #[cfg(feature = "terrain")]
    pub fn mark_terrain_generated_node(&mut self, node: NodeHandle, owner: NodeHandle) -> bool {
        if node == owner || self.terrain_instance(owner).is_none() {
            return false;
        }
        let mut ancestor = self.node(node).and_then(Node::parent);
        for _ in 0..self.nodes.len() {
            let Some(current) = ancestor else {
                return false;
            };
            if current == owner {
                self.terrain_generated_owners.insert(node, owner);
                return true;
            }
            ancestor = self.node(current).and_then(Node::parent);
        }
        false
    }

    /// Returns the authored owner of a runtime-only generated subtree.
    /// Available even without terrain so persistence can detect feature unification.
    #[must_use]
    pub fn terrain_generated_owner(&self, node: NodeHandle) -> Option<NodeHandle> {
        #[cfg(feature = "terrain")]
        {
            let mut current = Some(node);
            for _ in 0..self.nodes.len() {
                let handle = current?;
                if let Some(owner) = self.terrain_generated_owners.get(handle) {
                    return Some(*owner);
                }
                current = self.node(handle).and_then(Node::parent);
            }
        }
        #[cfg(not(feature = "terrain"))]
        let _ = node;
        None
    }

    #[must_use]
    pub fn is_terrain_generated_node(&self, node: NodeHandle) -> bool {
        self.terrain_generated_owner(node).is_some()
    }

    /// Owners whose generated meshes already draw their terrain surface.
    #[cfg(feature = "terrain")]
    #[must_use]
    pub fn terrain_owners_with_generated_meshes(&self) -> std::collections::BTreeSet<NodeHandle> {
        if self.terrain_generated_owners.is_empty() {
            return std::collections::BTreeSet::new();
        }
        self.meshes
            .iter()
            .filter_map(|(node, _)| self.terrain_generated_owner(node))
            .collect()
    }

    #[cfg(feature = "terrain")]
    pub fn remove_terrain_generated_nodes(&mut self, owner: NodeHandle) {
        let roots: Vec<_> = self
            .terrain_generated_owners
            .iter()
            .filter_map(|(node, candidate)| (*candidate == owner).then_some(node))
            .collect();
        for root in roots {
            if self.node(root).is_some() {
                self.remove_node(root);
            }
        }
    }

    #[must_use]
    pub fn has_terrain_instances(&self) -> bool {
        #[cfg(feature = "terrain")]
        {
            !self.terrain_instances.is_empty()
        }
        #[cfg(not(feature = "terrain"))]
        {
            false
        }
    }

    /// Sets the mesh component for a node.
    pub fn set_mesh(&mut self, handle: NodeHandle, mesh: Mesh) {
        self.render_preparation.morph_dirty = true;
        self.meshes.inner_mut_for(self.id).insert(handle, mesh);
        self.record_render_mutation(handle, SceneMutationFlags::RENDERABLE);
    }

    /// Gets a reference to the node's Mesh component
    #[inline]
    pub fn mesh(&self, handle: NodeHandle) -> Option<&Mesh> {
        self.meshes.get(handle)
    }

    /// Gets a conservatively tracked mutable reference to the node's mesh.
    ///
    /// Prefer narrow setters or [`Scene::edit_node`] when possible; an escaping
    /// mutable mesh reference necessarily records a renderable mutation.
    pub fn mesh_mut(&mut self, handle: NodeHandle) -> Option<&mut Mesh> {
        if !self.meshes.contains_key(handle) {
            return None;
        }
        self.render_preparation.morph_dirty = true;
        self.record_render_mutation(handle, SceneMutationFlags::RENDERABLE);
        self.meshes.inner_mut_for(self.id).get_mut(handle)
    }

    #[inline]
    pub(crate) fn set_mesh_shadow_flags_tracked(
        &mut self,
        handle: NodeHandle,
        cast_shadows: Option<bool>,
        receive_shadows: Option<bool>,
    ) -> bool {
        let Some(mesh) = self.meshes.get(handle) else {
            return false;
        };
        let cast_changed = cast_shadows.is_some_and(|cast| mesh.cast_shadows != cast);
        let receive_changed =
            receive_shadows.is_some_and(|receive| mesh.receive_shadows != receive);
        if !cast_changed && !receive_changed {
            return false;
        }

        let mesh = self
            .meshes
            .inner_mut_for(self.id)
            .get_mut(handle)
            .expect("validated scene mesh disappeared");
        if let Some(cast) = cast_shadows {
            mesh.cast_shadows = cast;
        }
        if let Some(receive) = receive_shadows {
            mesh.receive_shadows = receive;
        }
        self.record_render_mutation(handle, SceneMutationFlags::RENDERABLE);
        true
    }

    /// Commits renderer-owned morph history after queue submission without
    /// reporting a renderable mutation. This changes only the temporal CPU
    /// baseline and GPU-uniform update countdown; geometry, material,
    /// visibility, bounds, and shader classification remain unchanged.
    #[doc(hidden)]
    pub fn commit_submitted_morph_history(&mut self, handle: NodeHandle) -> bool {
        let Some(mesh) = self.meshes.inner_mut_for(self.id).get_mut(handle) else {
            return false;
        };
        mesh.commit_morph_history();
        true
    }

    #[cfg(feature = "3dgs")]
    /// Attaches a Gaussian runtime asset to a node.
    ///
    /// Replacing the asset preserves presentation state already configured for
    /// the node. A newly attached asset starts with no presentation effect.
    pub fn set_gaussian_asset(&mut self, handle: NodeHandle, asset: GaussianAssetHandle) {
        match self
            .gaussian_instances
            .inner_mut_for(self.id)
            .get_mut(handle)
        {
            Some(instance) => instance.asset = asset,
            None => {
                self.gaussian_instances
                    .inner_mut_for(self.id)
                    .insert(handle, GaussianInstance::new(asset));
            }
        }
        self.record_render_mutation(handle, SceneMutationFlags::RENDERABLE);
    }

    #[cfg(feature = "3dgs")]
    /// Gets the Gaussian asset handle attached to a node.
    pub fn gaussian_asset(&self, handle: NodeHandle) -> Option<GaussianAssetHandle> {
        self.gaussian_instances
            .get(handle)
            .map(|instance| instance.asset)
    }

    #[cfg(feature = "3dgs")]
    /// Replaces the complete Gaussian instance attached to a node.
    pub fn set_gaussian_instance(&mut self, handle: NodeHandle, instance: GaussianInstance) {
        self.gaussian_instances
            .inner_mut_for(self.id)
            .insert(handle, instance);
        self.record_render_mutation(handle, SceneMutationFlags::RENDERABLE);
    }

    #[cfg(feature = "3dgs")]
    /// Gets the Gaussian instance attached to a node.
    #[inline]
    pub fn gaussian_instance(&self, handle: NodeHandle) -> Option<&GaussianInstance> {
        self.gaussian_instances.get(handle)
    }

    #[cfg(feature = "3dgs")]
    /// Gets a conservatively tracked mutable Gaussian instance.
    ///
    /// Prefer [`Scene::edit_gaussian_instance`] or
    /// [`Scene::edit_gaussian_presentation`] in per-frame paths so equal edits
    /// do not create render-world work.
    pub fn gaussian_instance_mut(&mut self, handle: NodeHandle) -> Option<&mut GaussianInstance> {
        if !self.gaussian_instances.contains_key(handle) {
            return None;
        }
        self.record_render_mutation(handle, SceneMutationFlags::RENDERABLE);
        self.gaussian_instances
            .inner_mut_for(self.id)
            .get_mut(handle)
    }

    #[cfg(feature = "3dgs")]
    /// Edits a Gaussian instance and records a renderable mutation only when
    /// its value changes.
    pub fn edit_gaussian_instance<R>(
        &mut self,
        handle: NodeHandle,
        edit: impl FnOnce(&mut GaussianInstance) -> R,
    ) -> Option<R> {
        let before = *self.gaussian_instances.get(handle)?;
        let mut after = before;
        let result = edit(&mut after);
        if after != before {
            *self
                .gaussian_instances
                .inner_mut_for(self.id)
                .get_mut(handle)
                .expect("validated Gaussian instance disappeared") = after;
            self.record_render_mutation(handle, SceneMutationFlags::RENDERABLE);
        }
        Some(result)
    }

    #[cfg(feature = "3dgs")]
    /// Replaces the presentation state of an attached Gaussian instance.
    ///
    /// Returns whether a value changed. A node without a Gaussian instance is
    /// left untouched.
    pub fn set_gaussian_presentation(
        &mut self,
        handle: NodeHandle,
        presentation: GaussianPresentation,
    ) -> bool {
        let Some(instance) = self
            .gaussian_instances
            .inner_mut_for(self.id)
            .get_mut(handle)
        else {
            return false;
        };
        if instance.presentation == presentation {
            return false;
        }
        instance.presentation = presentation;
        self.record_render_mutation(handle, SceneMutationFlags::RENDERABLE);
        true
    }

    #[cfg(feature = "3dgs")]
    /// Gets the presentation state of an attached Gaussian instance.
    #[inline]
    pub fn gaussian_presentation(&self, handle: NodeHandle) -> Option<&GaussianPresentation> {
        self.gaussian_instances
            .get(handle)
            .map(|instance| &instance.presentation)
    }

    #[cfg(feature = "3dgs")]
    /// Edits Gaussian presentation state and records a renderable mutation only
    /// when its value changes.
    pub fn edit_gaussian_presentation<R>(
        &mut self,
        handle: NodeHandle,
        edit: impl FnOnce(&mut GaussianPresentation) -> R,
    ) -> Option<R> {
        self.edit_gaussian_instance(handle, |instance| edit(&mut instance.presentation))
    }

    #[cfg(feature = "3dgs")]
    /// Sets whether an attached Gaussian instance casts shadows.
    ///
    /// Returns whether the value changed. A node without a Gaussian instance
    /// is left untouched.
    pub fn set_gaussian_cast_shadows(&mut self, handle: NodeHandle, cast_shadows: bool) -> bool {
        let Some(instance) = self
            .gaussian_instances
            .inner_mut_for(self.id)
            .get_mut(handle)
        else {
            return false;
        };
        if instance.cast_shadows == cast_shadows {
            return false;
        }
        instance.cast_shadows = cast_shadows;
        self.record_render_mutation(handle, SceneMutationFlags::RENDERABLE);
        true
    }

    #[cfg(feature = "3dgs")]
    /// Gets whether an attached Gaussian instance casts shadows.
    #[inline]
    pub fn gaussian_cast_shadows(&self, handle: NodeHandle) -> Option<bool> {
        self.gaussian_instances
            .get(handle)
            .map(|instance| instance.cast_shadows)
    }

    #[cfg(feature = "3dgs")]
    /// Replaces the native raster surface settings of an attached Gaussian
    /// instance. Returns whether the value changed.
    pub fn set_gaussian_native_surface(
        &mut self,
        handle: NodeHandle,
        settings: GaussianNativeSurfaceSettings,
    ) -> bool {
        let Some(instance) = self
            .gaussian_instances
            .inner_mut_for(self.id)
            .get_mut(handle)
        else {
            return false;
        };
        if instance.native_surface == settings {
            return false;
        }
        instance.native_surface = settings;
        self.record_render_mutation(handle, SceneMutationFlags::RENDERABLE);
        true
    }

    #[cfg(feature = "3dgs")]
    /// Gets the native raster surface settings of an attached Gaussian
    /// instance.
    #[inline]
    pub fn gaussian_native_surface(
        &self,
        handle: NodeHandle,
    ) -> Option<&GaussianNativeSurfaceSettings> {
        self.gaussian_instances
            .get(handle)
            .map(|instance| &instance.native_surface)
    }

    #[cfg(feature = "3dgs")]
    /// Edits native raster surface settings and records a renderable mutation
    /// only when their value changes.
    pub fn edit_gaussian_native_surface<R>(
        &mut self,
        handle: NodeHandle,
        edit: impl FnOnce(&mut GaussianNativeSurfaceSettings) -> R,
    ) -> Option<R> {
        self.edit_gaussian_instance(handle, |instance| edit(&mut instance.native_surface))
    }

    #[cfg(feature = "3dgs")]
    /// Replaces the approximate material used by native Gaussian lighting.
    /// Returns whether the value changed.
    pub fn set_gaussian_native_material(
        &mut self,
        handle: NodeHandle,
        material: GaussianNativeApproximateMaterial,
    ) -> bool {
        let Some(instance) = self
            .gaussian_instances
            .inner_mut_for(self.id)
            .get_mut(handle)
        else {
            return false;
        };
        if instance.native_surface.material() == &material {
            return false;
        }
        instance.native_surface.set_material(material);
        self.record_render_mutation(handle, SceneMutationFlags::RENDERABLE);
        true
    }

    #[cfg(feature = "3dgs")]
    /// Gets the approximate material used by native Gaussian lighting.
    #[inline]
    pub fn gaussian_native_material(
        &self,
        handle: NodeHandle,
    ) -> Option<&GaussianNativeApproximateMaterial> {
        self.gaussian_native_surface(handle)
            .map(GaussianNativeSurfaceSettings::material)
    }

    #[cfg(feature = "3dgs")]
    /// Edits the approximate native material and records a renderable mutation
    /// only when its value changes.
    pub fn edit_gaussian_native_material<R>(
        &mut self,
        handle: NodeHandle,
        edit: impl FnOnce(&mut GaussianNativeApproximateMaterial) -> R,
    ) -> Option<R> {
        self.edit_gaussian_instance(handle, |instance| {
            edit(instance.native_surface.material_mut())
        })
    }

    #[cfg(feature = "3dgs")]
    /// Sets the streamed LOD constraint for an attached Gaussian instance.
    ///
    /// Returns whether a value changed. Non-streamed assets retain the setting
    /// but otherwise ignore it.
    pub fn set_gaussian_lod_constraint(
        &mut self,
        handle: NodeHandle,
        lod_constraint: GaussianLodConstraint,
    ) -> bool {
        let Some(instance) = self
            .gaussian_instances
            .inner_mut_for(self.id)
            .get_mut(handle)
        else {
            return false;
        };
        if instance.lod_constraint == lod_constraint {
            return false;
        }
        instance.lod_constraint = lod_constraint;
        self.record_render_mutation(handle, SceneMutationFlags::RENDERABLE);
        true
    }

    #[cfg(feature = "3dgs")]
    /// Gets the streamed LOD constraint for an attached Gaussian instance.
    #[inline]
    pub fn gaussian_lod_constraint(&self, handle: NodeHandle) -> Option<GaussianLodConstraint> {
        self.gaussian_instances
            .get(handle)
            .map(|instance| instance.lod_constraint)
    }

    #[cfg(feature = "3dgs")]
    /// Creates a named node with a Gaussian runtime asset and adds it as a root.
    pub fn add_gaussian_asset(
        &mut self,
        name: &str,
        asset_handle: GaussianAssetHandle,
    ) -> NodeHandle {
        let handle = self.create_node_with_name(name);
        self.gaussian_instances
            .inner_mut_for(self.id)
            .insert(handle, GaussianInstance::new(asset_handle));
        self.root_nodes.push(handle);
        self.record_render_mutation(handle, SceneMutationFlags::RENDERABLE);
        handle
    }

    #[cfg(feature = "3dgs")]
    /// Creates a named root node with a complete Gaussian instance.
    pub fn add_gaussian_instance(&mut self, name: &str, instance: GaussianInstance) -> NodeHandle {
        let handle = self.create_node_with_name(name);
        self.gaussian_instances
            .inner_mut_for(self.id)
            .insert(handle, instance);
        self.root_nodes.push(handle);
        self.record_render_mutation(handle, SceneMutationFlags::RENDERABLE);
        handle
    }

    /// Returns `true` if the scene contains any Gaussian splatting assets.
    ///
    /// Available with every feature set; returns `false` without `3dgs`.
    /// Downstream capability checks can therefore detect content even when
    /// Cargo enables this crate's features through another dependency.
    #[inline]
    #[must_use]
    pub fn has_gaussian_assets(&self) -> bool {
        #[cfg(feature = "3dgs")]
        {
            !self.gaussian_instances.is_empty()
        }
        #[cfg(not(feature = "3dgs"))]
        {
            false
        }
    }

    /// Sets the Camera component and initializes its cached pose from the node.
    ///
    /// A clean node will not be visited by the next incremental transform
    /// flush, so inserting or replacing its camera must refresh the cache now.
    /// Pending node edits still flow through the normal dirty-subtree flush.
    pub fn set_camera(&mut self, handle: NodeHandle, mut camera: Camera) {
        if let Some(node) = self.nodes.get(handle) {
            camera.update_view_projection(&node.transform.world_matrix);
        }
        self.cameras.insert(handle, camera);
    }

    /// Gets a reference to the node's Camera component
    pub fn camera(&self, handle: NodeHandle) -> Option<&Camera> {
        self.cameras.get(handle)
    }

    /// Gets a mutable reference to the node's camera component.
    ///
    /// Camera components are extracted every frame and are not part of the
    /// persistent RenderWorld mutation domain. Use [`Scene::edit_camera_bundle`]
    /// when the node transform must be edited alongside the camera.
    pub fn camera_mut(&mut self, handle: NodeHandle) -> Option<&mut Camera> {
        self.cameras.get_mut(handle)
    }

    /// Returns whether any camera has nondefault debug visualization settings.
    ///
    /// Includes custom scale changes even when the selected mode is disabled.
    /// Available with every feature set; returns `false` without `debug_view`.
    #[must_use]
    pub fn has_debug_view_overrides(&self) -> bool {
        #[cfg(feature = "debug_view")]
        {
            let default = crate::camera::DebugViewSettings::default();
            self.cameras
                .iter()
                .any(|(_, camera)| camera.debug_view != default)
        }
        #[cfg(not(feature = "debug_view"))]
        {
            false
        }
    }

    /// Sets the Light component for a node
    pub fn set_light(&mut self, handle: NodeHandle, light: Light) {
        self.lights.insert(handle, light);
    }

    /// Gets a reference to the node's Light component
    pub fn light(&self, handle: NodeHandle) -> Option<&Light> {
        self.lights.get(handle)
    }

    /// Gets a mutable reference to the node's light component.
    ///
    /// Light components are extracted every frame and are not part of the
    /// persistent RenderWorld mutation domain. Use [`Scene::edit_light_bundle`]
    /// when the node transform must be edited alongside the light.
    pub fn light_mut(&mut self, handle: NodeHandle) -> Option<&mut Light> {
        self.lights.get_mut(handle)
    }

    /// Binds a skeleton to a node
    pub fn bind_skeleton(
        &mut self,
        handle: NodeHandle,
        skeleton_key: SkeletonKey,
        bind_mode: BindMode,
    ) {
        if let Some(node) = self.nodes.get(handle) {
            self.render_preparation.skeletons_dirty = true;
            self.render_preparation.skin_layout.inputs = None;
            let bind_matrix_inv = node.transform.world_matrix.inverse();
            self.skins.inner_mut_for(self.id).insert(
                handle,
                SkinBinding {
                    skeleton: skeleton_key,
                    bind_mode,
                    bind_matrix_inv,
                },
            );
            self.record_render_mutation(handle, SceneMutationFlags::RENDERABLE);
        }
    }

    /// Gets the node's skin binding
    pub fn skin_binding(&self, handle: NodeHandle) -> Option<&SkinBinding> {
        self.skins.get(handle)
    }

    /// Sets morph weights
    pub fn set_morph_weights(&mut self, handle: NodeHandle, weights: Vec<f32>) {
        self.render_preparation.morph_dirty = true;
        self.morph_weights
            .inner_mut_for(self.id)
            .insert(handle, weights);
        self.record_render_mutation(handle, SceneMutationFlags::RENDERABLE);
    }

    /// Gets morph weights
    pub fn morph_weights(&self, handle: NodeHandle) -> Option<&[f32]> {
        self.morph_weights.get(handle).map(Vec::as_slice)
    }

    /// Gets a conservatively tracked mutable slice of morph weights.
    pub fn morph_weights_mut(&mut self, handle: NodeHandle) -> Option<&mut [f32]> {
        if !self.morph_weights.contains_key(handle) {
            return None;
        }
        self.render_preparation.morph_dirty = true;
        self.record_render_mutation(handle, SceneMutationFlags::RENDERABLE);
        self.morph_weights
            .inner_mut_for(self.id)
            .get_mut(handle)
            .map(Vec::as_mut_slice)
    }

    /// Sets morph weights for a node (from POD data)
    pub fn set_morph_weights_from_pod(
        &mut self,
        handle: NodeHandle,
        data: &myth_animation::values::MorphWeightData,
    ) {
        self.render_preparation.morph_dirty = true;
        self.record_render_mutation(handle, SceneMutationFlags::RENDERABLE);
        let weights = self
            .morph_weights
            .inner_mut_for(self.id)
            .entry(handle)
            .unwrap()
            .or_default();

        if weights.len() != data.weights.len() {
            weights.resize(data.weights.len(), 0.0);
        }
        weights.copy_from_slice(&data.weights);
    }

    // ========================================================================
    // Iterate over all active lights in the scene
    // ========================================================================

    pub fn iter_active_lights(&self) -> impl Iterator<Item = (&Light, &Affine3A)> {
        self.lights.iter().filter_map(move |(node_handle, light)| {
            let node = self.nodes.get(node_handle)?;
            if node.visible {
                Some((light, &node.transform.world_matrix))
            } else {
                None
            }
        })
    }

    // ========================================================================
    // Component Bundle API
    // ========================================================================

    /// Gets a read-only `(Transform, Camera)` bundle for the main camera.
    pub fn main_camera_bundle(&self) -> Option<(&Transform, &Camera)> {
        let node_handle = self.active_camera?;
        self.camera_bundle(node_handle)
    }

    /// Gets a read-only `(Transform, Camera)` bundle for a camera node.
    pub fn camera_bundle(&self, node_handle: NodeHandle) -> Option<(&Transform, &Camera)> {
        let transform = &self.nodes.get(node_handle)?.transform;
        let camera = self.cameras.get(node_handle)?;
        Some((transform, camera))
    }

    /// Edits the active camera and its node transform through an exact tracked
    /// callback. Camera-only changes do not affect the persistent RenderWorld.
    pub fn edit_main_camera_bundle<R>(
        &mut self,
        edit: impl FnOnce(&mut Transform, &mut Camera) -> R,
    ) -> Option<R> {
        let node_handle = self.active_camera?;
        self.edit_camera_bundle(node_handle, edit)
    }

    /// Edits a camera and its node transform through an exact tracked callback.
    ///
    /// This is the preferred narrow API for per-frame camera control.
    pub fn edit_camera_bundle<R>(
        &mut self,
        node_handle: NodeHandle,
        edit: impl FnOnce(&mut Transform, &mut Camera) -> R,
    ) -> Option<R> {
        if !self.cameras.contains_key(node_handle) {
            return None;
        }

        let (result, transform_changed) = {
            let node = self.nodes.inner_mut_for(self.id).get_mut(node_handle)?;
            let camera = self.cameras.get_mut(node_handle)?;
            let mut transaction = TransformEditTransaction::new(&mut node.transform);
            let result = edit(transaction.transform(), camera);
            let changed = transaction.commit();
            (result, changed)
        };
        if transform_changed {
            self.record_render_mutation(node_handle, SceneMutationFlags::TRANSFORM);
        }
        Some(result)
    }

    /// Gets a read-only `(Transform, Light)` bundle for a light node.
    pub fn light_bundle(&self, node_handle: NodeHandle) -> Option<(&Transform, &Light)> {
        let transform = &self.nodes.get(node_handle)?.transform;
        let light = self.lights.get(node_handle)?;
        Some((transform, light))
    }

    /// Edits a light and its node transform through an exact tracked callback.
    ///
    /// Light-only changes do not affect the persistent RenderWorld. Local TRS
    /// changes are published only when the callback actually changes them.
    pub fn edit_light_bundle<R>(
        &mut self,
        node_handle: NodeHandle,
        edit: impl FnOnce(&mut Transform, &mut Light) -> R,
    ) -> Option<R> {
        if !self.lights.contains_key(node_handle) {
            return None;
        }

        let (result, transform_changed) = {
            let node = self.nodes.inner_mut_for(self.id).get_mut(node_handle)?;
            let light = self.lights.get_mut(node_handle)?;
            let mut transaction = TransformEditTransaction::new(&mut node.transform);
            let result = edit(transaction.transform(), light);
            let changed = transaction.commit();
            (result, changed)
        };
        if transform_changed {
            self.record_render_mutation(node_handle, SceneMutationFlags::TRANSFORM);
        }
        Some(result)
    }

    // ========================================================================
    // Matrix Update Pipeline
    // ========================================================================

    /// Returns the most recent transform-update sample. After an extraction
    /// flush this is the exact aggregate since the preceding extraction
    /// boundary, including simulation-side updates from the same frame.
    #[inline]
    #[must_use]
    pub const fn last_transform_update_stats(&self) -> transform_system::TransformUpdateStats {
        self.last_transform_update_stats
    }

    /// Explicit non-hot-path maintenance hook for releasing transform-system
    /// scratch capacity after a historical workload spike.
    #[inline]
    pub fn trim_transform_update_capacity(&mut self) -> bool {
        self.transform_update_state.trim_idle_capacity()
    }

    /// Updates only dirty transform subtrees, falling back to a full traversal
    /// after untracked raw node-storage mutation.
    pub fn update_matrix_world(&mut self) -> transform_system::TransformUpdateStats {
        let stats = self.update_matrix_world_impl(true);
        self.pending_render_transform_update_stats.merge(stats);
        self.pending_render_transform_update_stats.retained_bytes = stats.retained_bytes;
        self.last_transform_update_stats = stats;
        stats
    }

    /// Behavior queries are inside one simulation tick, not another previous-
    /// transform settlement boundary. Keep their work in the extraction sample.
    pub(crate) fn refresh_behavior_world_matrices(&mut self) {
        let stats = self.update_matrix_world_impl(false);
        self.pending_render_transform_update_stats.merge(stats);
        self.pending_render_transform_update_stats.retained_bytes = stats.retained_bytes;
        self.last_transform_update_stats = stats;
    }

    /// Materializes transform mutations before a renderer extracts the Scene.
    ///
    /// Unlike the simulation update, this does not consume compatibility
    /// `previous_world_matrix` settlement left by an earlier update in the
    /// same frame. A completely clean Scene is O(1); its returned and published
    /// work sample describes only this flush. `last_transform_update_stats`
    /// publishes the aggregate since the preceding extraction boundary so RDG
    /// diagnostics also include simulation-side hierarchy work from this frame.
    pub fn flush_dirty_world_matrices(&mut self) -> transform_system::TransformUpdateStats {
        let stats = self.update_matrix_world_impl(false);
        let mut aggregate = std::mem::take(&mut self.pending_render_transform_update_stats);
        aggregate.merge(stats);
        aggregate.retained_bytes = stats.retained_bytes;
        self.last_transform_update_stats = aggregate;
        stats
    }

    fn update_matrix_world_impl(
        &mut self,
        settle_previous: bool,
    ) -> transform_system::TransformUpdateStats {
        let nodes_storage_generation = self.nodes.external_mutation_generation();
        if nodes_storage_generation
            != self
                .transform_update_state
                .observed_nodes_storage_generation
        {
            self.transform_update_state.full_traversal_required = true;
        }
        if !settle_previous
            && !self.transform_update_state.full_traversal_required
            && self.transform_update_state.dirty_roots.is_empty()
        {
            return transform_system::TransformUpdateStats {
                retained_bytes: self.transform_update_state.estimated_retained_bytes(),
                ..Default::default()
            };
        }

        let mut untracked_hierarchy = false;
        for &handle in &self.transform_update_state.dirty_roots {
            if self
                .nodes
                .inner_mut_for(self.id)
                .get_mut(handle)
                .is_some_and(Node::take_untracked_hierarchy_mutation)
            {
                self.mutation_journal.record(
                    handle,
                    SceneMutationFlags::TOPOLOGY
                        | SceneMutationFlags::TRANSFORM
                        | SceneMutationFlags::RENDERABLE,
                );
                untracked_hierarchy = true;
            }
        }
        if untracked_hierarchy {
            self.render_preparation.skeletons_dirty = true;
            self.render_preparation.morph_dirty = true;
            self.mutation_journal
                .force_full_rebuild(SceneFullRebuildReasons::UNTRACKED_HIERARCHY);
            self.transform_update_state.full_traversal_required = true;
        }

        let (dirty_roots_examined, dirty_root_parent_links_examined) = self
            .transform_update_state
            .coalesce_dirty_roots(self.nodes.inner());
        let mut stats = transform_system::TransformUpdateStats {
            dirty_roots_examined,
            dirty_root_parent_links_examined,
            ..Default::default()
        };
        let preparation = &mut self.render_preparation;
        let has_skin_dependencies = !preparation.skin_layout.palettes_by_node.is_empty();
        let mut on_propagated = |node| {
            if has_skin_dependencies {
                preparation.skeletons_dirty |= preparation.skin_layout.invalidate_node(node);
            }
        };
        if self.transform_update_state.full_traversal_required {
            #[cfg(all(feature = "parallel_transforms", not(target_arch = "wasm32")))]
            {
                self.transform_update_state.parallel_forest = None;
            }
            let update = transform_system::update_hierarchy_iterative_with_scratch(
                self.nodes.inner_mut_for(self.id),
                &mut self.cameras,
                &self.root_nodes,
                &mut self.transform_update_state.update_stack,
                on_propagated,
            );
            stats.merge(update);
            stats.full_traversal = true;
            if stats.untracked_hierarchy_mutations != 0 {
                self.render_preparation.skeletons_dirty = true;
                self.render_preparation.morph_dirty = true;
                self.mutation_journal
                    .force_full_rebuild(SceneFullRebuildReasons::UNTRACKED_HIERARCHY);
            }
            self.transform_update_state.full_traversal_required = false;
            self.transform_update_state
                .observed_nodes_storage_generation = self.nodes.external_mutation_generation();
            self.transform_update_state.clear_dirty_roots();
            self.transform_update_state.clear_settle_roots();
            self.transform_update_state.settle_full_traversal = stats.changed_world_matrices != 0;
            stats.retained_bytes = self.transform_update_state.estimated_retained_bytes();
            self.render_preparation.skeletons_dirty |= stats.changed_world_matrices != 0;
            return stats;
        }

        if settle_previous {
            self.transform_update_state
                .coalesce_settle_roots(self.nodes.inner());
        }
        if settle_previous && self.transform_update_state.settle_full_traversal {
            let settle = transform_system::settle_previous_subtrees_with_scratch(
                self.nodes.inner_mut_for(self.id),
                &self.root_nodes,
                &mut self.transform_update_state.settle_stack,
            );
            stats.merge(settle);
            self.transform_update_state.settle_full_traversal = false;
        } else if settle_previous && !self.transform_update_state.settle_roots.is_empty() {
            let settle = transform_system::settle_previous_subtrees_with_scratch(
                self.nodes.inner_mut_for(self.id),
                &self.transform_update_state.settle_roots,
                &mut self.transform_update_state.settle_stack,
            );
            stats.merge(settle);
            self.transform_update_state.clear_settle_roots();
        }

        if !self.transform_update_state.dirty_roots.is_empty() {
            #[cfg(all(feature = "parallel_transforms", not(target_arch = "wasm32")))]
            let parallel = if self.parallel_world_transforms {
                transform_system::parallel::try_update(
                    &mut self.transform_update_state.parallel_forest,
                    self.nodes.inner_mut_for(self.id),
                    &mut self.cameras,
                    &self.transform_update_state.dirty_roots,
                    has_skin_dependencies.then_some(&mut on_propagated),
                )
            } else {
                None
            };
            let mut update_sequential = || {
                transform_system::update_subtrees_iterative_with_scratch(
                    self.nodes.inner_mut_for(self.id),
                    &mut self.cameras,
                    &self.transform_update_state.dirty_roots,
                    &mut self.transform_update_state.update_stack,
                    &mut on_propagated,
                )
            };
            #[cfg(all(feature = "parallel_transforms", not(target_arch = "wasm32")))]
            let update = parallel.unwrap_or_else(&mut update_sequential);
            #[cfg(not(all(feature = "parallel_transforms", not(target_arch = "wasm32"))))]
            let update = update_sequential();
            stats.merge(update);
            if settle_previous {
                self.transform_update_state
                    .finish_dirty_update(update.changed_world_matrices != 0);
            } else {
                self.transform_update_state
                    .finish_dirty_update_preserving_settles(update.changed_world_matrices != 0);
            }
        }

        stats.retained_bytes = self.transform_update_state.estimated_retained_bytes();
        self.render_preparation.skeletons_dirty |= stats.changed_world_matrices != 0;
        stats
    }

    /// Updates world matrices for a specified subtree
    pub fn update_subtree(
        &mut self,
        root_handle: NodeHandle,
    ) -> transform_system::TransformUpdateStats {
        self.transform_update_state
            .mark_dirty_root(self.nodes.inner(), root_handle);
        self.update_matrix_world()
    }

    // ========================================================================
    // Resource Management API
    // ========================================================================

    pub fn add_mesh(&mut self, mesh: Mesh) -> NodeHandle {
        let node_handle = self.create_node_with_name(&mesh.name);
        self.meshes.inner_mut_for(self.id).insert(node_handle, mesh);
        self.root_nodes.push(node_handle);
        self.record_render_mutation(node_handle, SceneMutationFlags::RENDERABLE);
        node_handle
    }

    pub fn add_mesh_to_parent(&mut self, mesh: Mesh, parent: NodeHandle) -> NodeHandle {
        let node_handle = self.create_node_with_name(&mesh.name);
        self.meshes.inner_mut_for(self.id).insert(node_handle, mesh);
        self.record_render_mutation(node_handle, SceneMutationFlags::RENDERABLE);
        self.attach(node_handle, parent);
        node_handle
    }

    pub fn add_skeleton(&mut self, skeleton: Skeleton) -> SkeletonKey {
        self.render_preparation.skeletons_dirty = true;
        self.render_preparation.skin_layout.inputs = None;
        self.skeleton_pool.inner_mut_for(self.id).insert(skeleton)
    }

    pub fn add_camera(&mut self, camera: Camera) -> NodeHandle {
        let node_handle = self.create_node_with_name("Camera");
        self.cameras.insert(node_handle, camera);
        self.root_nodes.push(node_handle);
        node_handle
    }

    pub fn add_camera_to_parent(&mut self, camera: Camera, parent: NodeHandle) -> NodeHandle {
        let node_handle = self.create_node_with_name("Camera");
        self.cameras.insert(node_handle, camera);
        self.attach(node_handle, parent);
        node_handle
    }

    pub fn add_light(&mut self, light: Light) -> NodeHandle {
        let node_handle = self.create_node_with_name("Light");
        self.lights.insert(node_handle, light);
        self.root_nodes.push(node_handle);
        node_handle
    }

    pub fn add_light_to_parent(&mut self, light: Light, parent: NodeHandle) -> NodeHandle {
        let node_handle = self.create_node_with_name("Light");
        self.lights.insert(node_handle, light);
        self.attach(node_handle, parent);
        node_handle
    }

    pub fn mark_as_split_primitive(&mut self, handle: NodeHandle) {
        self.split_primitive_tags
            .inner_mut_for(self.id)
            .insert(handle, SplitPrimitiveTag);
        self.record_render_mutation(handle, SceneMutationFlags::RENDERABLE);
    }

    /// Synchronizes shader macro definitions based on the current scene state.
    fn sync_shader_defines(&mut self) {
        let current_env_version = self.environment.version();

        // Only recompute if the environment version has changed since the last computation
        if self.last_env_version != current_env_version {
            let mut defines = ShaderDefines::new();

            // Recompute logic
            if self.environment.has_env_map() {
                defines.set("HAS_ENV_MAP", "1");
            }
            // ... additional defines based on scene state can be added here ...

            self.shader_defines = defines;
            self.last_env_version = current_env_version;
        }
    }

    /// Computes the scene's shader macro definitions
    ///
    /// Uses internal caching mechanism, only recalculates when Environment version changes.
    pub fn shader_defines(&self) -> &ShaderDefines {
        &self.shader_defines
    }

    // ========================================================================
    // Scene Update and Logic System
    // ========================================================================

    pub fn add_logic<L: SceneLogic>(&mut self, logic: L) {
        self.add_legacy_behavior(Box::new(logic));
    }

    /// Adds a logic instance created by an application-owned behavior factory.
    /// Factories and persistence codecs remain outside the runtime scene crate.
    pub fn add_boxed_logic(&mut self, logic: Box<dyn SceneLogic>) {
        self.add_legacy_behavior(logic);
    }

    /// Visits the actual current logic instances in their execution order.
    ///
    /// Application persistence adapters can upcast an instance to [`Any`] and
    /// read its typed state. No executable callback is serialized automatically.
    pub fn logic_instances(&self) -> impl ExactSizeIterator<Item = &dyn SceneLogic> {
        self.behavior_instances()
            .map(crate::BehaviorInstance::logic)
    }

    /// Whether this scene owns runtime logic callbacks. Persistence adapters
    /// use this to report unsupported executable state instead of dropping it.
    #[must_use]
    pub fn has_logic(&self) -> bool {
        self.behavior_instances().len() != 0
    }

    /// Shortcut method: Add closure logic (for quick prototyping)
    pub fn on_update<F>(&mut self, f: F)
    where
        F: FnMut(&mut Scene, &Input, f32) + Send + Sync + 'static,
    {
        self.add_logic(CallbackLogic(f));
    }

    /// Updates scene state (called every frame)
    pub fn update(&mut self, input: &Input, dt: f32) {
        if self.behavior_tick_active() {
            log::warn!("Ignoring recursive scene simulation update from a behavior callback");
            return;
        }
        #[cfg(feature = "scene_bench_support")]
        let mut probe = SceneUpdateProbe::new();
        #[cfg(feature = "scene_bench_support")]
        {
            self.bench_update_count = self.bench_update_count.wrapping_add(1);
            self.bench_behavior_classes = self
                .bench_update_count
                .is_multiple_of(120)
                .then(Default::default);
        }
        self.update_matrix_world();
        #[cfg(feature = "scene_bench_support")]
        probe.mark(0);
        // 1. Execute native behaviors before animation in authored order.
        let mut behaviors = self.begin_behavior_tick();
        #[cfg(feature = "scene_bench_support")]
        {
            probe.sample.behavior_instances = behaviors.len();
            probe.mark(1);
        }
        self.run_behavior_phase(
            &mut behaviors,
            crate::BehaviorPhase::BeforeAnimation,
            input,
            dt,
        );
        #[cfg(feature = "scene_bench_support")]
        probe.mark(2);

        // 2. Animation system update (modifies node Transform)
        self.update_animations(dt);
        #[cfg(feature = "scene_bench_support")]
        probe.mark(3);

        // 3. Late behaviors observe animated poses and can apply final adjustments.
        self.run_behavior_phase(
            &mut behaviors,
            crate::BehaviorPhase::AfterAnimation,
            input,
            dt,
        );
        #[cfg(feature = "scene_bench_support")]
        probe.mark(4);
        self.finish_behavior_tick(behaviors, input);
        #[cfg(feature = "scene_bench_support")]
        probe.mark(5);

        // 4. Refresh derived state consumed by rendering.
        self.refresh_behavior_world_matrices();
        #[cfg(feature = "scene_bench_support")]
        probe.mark(6);
        #[cfg(feature = "scene_bench_support")]
        self.update_skeletons_impl(Some(&mut probe.sample.skeletons));
        #[cfg(not(feature = "scene_bench_support"))]
        self.update_skeletons();
        #[cfg(feature = "scene_bench_support")]
        probe.mark(7);
        self.sync_morph_weights();
        #[cfg(feature = "scene_bench_support")]
        probe.mark(8);
        self.sync_shader_defines();
        #[cfg(feature = "scene_bench_support")]
        {
            probe.mark(9);
            if let Some(classes) = self.bench_behavior_classes.take() {
                probe.sample.behavior_classes_sampled = true;
                probe.sample.behavior_classes = classes;
            }
            self.latest_scene_update_timings = Some(probe.sample);
        }
    }

    /// Last completed simulation update; render-only preparation never replaces it.
    #[cfg(feature = "scene_bench_support")]
    #[must_use]
    pub fn latest_scene_update_timings(&self) -> Option<SceneUpdateTimings> {
        self.latest_scene_update_timings
    }

    /// Whether the current update uses the existing every-120-updates callback sample.
    ///
    /// Read-only: querying neither advances nor arms the benchmark cadence. Consumers
    /// can align sparse nested measurements with the sampled behavior callbacks.
    #[cfg(feature = "scene_bench_support")]
    #[must_use]
    pub fn behavior_bench_sampling_active(&self) -> bool {
        self.bench_behavior_classes.is_some()
    }

    #[cfg(feature = "scene_bench_support")]
    pub(crate) fn record_behavior_bench(&mut self, name: &'static str, elapsed_ns: u64) {
        let Some(classes) = self.bench_behavior_classes.as_mut() else {
            return;
        };
        let named = &mut classes[..15];
        let index = named
            .iter()
            .position(|entry| entry.name == name)
            .or_else(|| named.iter().position(|entry| entry.name.is_empty()))
            .unwrap_or(15);
        let entry = &mut classes[index];
        entry.name = if index == 15 { "<other>" } else { name };
        entry.calls = entry.calls.saturating_add(1);
        entry.elapsed_ns = entry.elapsed_ns.saturating_add(elapsed_ns);
    }

    /// Refreshes derived scene state without executing logic or advancing animation.
    ///
    /// Flushes late current-pose state for a render-side query or composition.
    ///
    /// Uses the same dirty/input-stamp checks as [`Self::publish_frame`], so an
    /// already prepared scene does not repeat skin or Morph passes. Tracked and
    /// raw-storage edits remain visible through their existing mutation authority.
    /// This does not publish/acknowledge a frame, initialize the world origin,
    /// execute behaviors or sample animation. Dirty transforms are materialized
    /// without consuming the pending `previous_world_matrix` settlement; that
    /// remains owned by the next simulation/compatibility update.
    ///
    /// [`Self::prepare_render`] retains its force-refresh compatibility behavior.
    pub fn flush_render_state(&mut self) {
        self.flush_dirty_world_matrices();
        if !self.skins.is_empty()
            && (self.render_preparation.skeletons_dirty
                || self.render_preparation.prepared_skeleton_inputs != self.skeleton_inputs())
        {
            self.update_skeletons();
        }
        if !self.morph_weights.is_empty()
            && (self.render_preparation.morph_dirty
                || self.render_preparation.prepared_morph_inputs != self.morph_inputs())
        {
            self.sync_morph_weights();
        }
        self.sync_shader_defines();
    }

    /// Updates world transforms, skinning matrices, Morph buffers and cached
    /// shader definitions after authored scene changes. Editors and headless
    /// tools can call this before rendering without running gameplay callbacks
    /// or evaluating animation mixers. [`Self::update`] performs the same refresh
    /// after simulation, keeping behavior queries within one previous-transform
    /// settlement boundary.
    pub fn prepare_render(&mut self) {
        self.update_matrix_world();
        self.update_skeletons();
        self.sync_morph_weights();
        self.sync_shader_defines();
    }

    fn refresh_skin_layout(&mut self) -> bool {
        let inputs = self.skeleton_inputs();
        let layout = &mut self.render_preparation.skin_layout;
        if layout.inputs == Some(inputs) {
            return false;
        }

        let mut palettes = FxHashMap::default();
        layout.meshes_by_root.clear();
        for (mesh, binding) in &self.skins {
            if self.nodes.contains_key(mesh) {
                // The last live binding in storage order determines the pose
                // for a palette shared by several mesh parts.
                palettes.insert(
                    binding.skeleton,
                    PaletteBinding {
                        prepared_version: None,
                        node: mesh,
                        mode: binding.bind_mode,
                        bind_matrix_inv: binding.bind_matrix_inv,
                    },
                );
            }

            // Keep all bounds dependencies, including raw bindings with an
            // absent mesh node, as in the extraction-time scan.
            if let Some(root) = self
                .skeleton_pool
                .get(binding.skeleton)
                .and_then(Skeleton::root_bone)
            {
                layout.meshes_by_root.entry(root).or_default().push(mesh);
            }
        }
        // If a bound mesh is also a root, propagation can depend on binding
        // order. In that case extraction keeps the original ordered scan.
        layout.has_nested_roots = layout
            .meshes_by_root
            .keys()
            .any(|root| self.skins.contains_key(*root));
        layout.palettes.clear();
        layout.palettes.extend(palettes);
        layout.palettes_by_node.clear();
        for (index, &(key, binding)) in layout.palettes.iter().enumerate() {
            let Some(skeleton) = self.skeleton_pool.get(key) else {
                continue;
            };
            // A joint can drive several palettes. Only the winning attached
            // binding depends on its mesh transform; detached binds are fixed.
            let mesh = (binding.mode == BindMode::Attached).then_some(binding.node);
            for node in skeleton.bones.iter().copied().chain(mesh) {
                let indices = layout.palettes_by_node.entry(node).or_default();
                if indices.last() != Some(&index) {
                    indices.push(index);
                }
            }
        }
        layout.inputs = Some(inputs);
        true
    }

    /// Root-bone dependencies for retained render bounds, grouped by rig root.
    /// If preparation is missing, stale, or order-sensitive, scan the bindings.
    #[doc(hidden)]
    pub fn skin_bounds_dependencies(
        &self,
    ) -> Option<impl Iterator<Item = (NodeHandle, &[NodeHandle])> + '_> {
        let layout = &self.render_preparation.skin_layout;
        if layout.has_nested_roots || layout.inputs != Some(self.skeleton_inputs()) {
            return None;
        }

        Some(
            layout
                .meshes_by_root
                .iter()
                .map(|(&root, meshes)| (root, meshes.as_slice())),
        )
    }

    fn skeleton_inputs(&self) -> [SceneStorageStamp; 3] {
        [
            self.nodes.external_mutation_generation(),
            self.skins.external_mutation_generation(),
            self.skeleton_pool.external_mutation_generation(),
        ]
    }

    fn morph_inputs(&self) -> [SceneStorageStamp; 4] {
        [
            self.nodes.external_mutation_generation(),
            self.meshes.external_mutation_generation(),
            self.morph_weights.external_mutation_generation(),
            self.split_primitive_tags.external_mutation_generation(),
        ]
    }

    pub fn update_skeletons(&mut self) {
        #[cfg(feature = "scene_bench_support")]
        self.update_skeletons_impl(None);
        #[cfg(not(feature = "scene_bench_support"))]
        self.update_skeletons_impl();
    }

    fn update_skeletons_impl(
        &mut self,
        #[cfg(feature = "scene_bench_support")] mut profile: Option<&mut SkeletonUpdateTimings>,
    ) {
        #[cfg(feature = "scene_bench_support")]
        let collect_started = profile.as_ref().map(|_| web_time::Instant::now());
        #[cfg(feature = "scene_bench_support")]
        let layout_rebuilt = self.refresh_skin_layout();
        #[cfg(not(feature = "scene_bench_support"))]
        self.refresh_skin_layout();
        let palettes = &mut self.render_preparation.skin_layout.palettes;

        #[cfg(feature = "scene_bench_support")]
        let compute_started = profile.as_deref_mut().map(|sample| {
            let now = web_time::Instant::now();
            sample.collect_dedup_ns = now
                .saturating_duration_since(collect_started.unwrap())
                .as_nanos()
                .min(u128::from(u64::MAX)) as u64;
            sample.bindings_scanned = if layout_rebuilt { self.skins.len() } else { 0 };
            sample.unique_skeletons = palettes.len();
            now
        });

        for (skeleton_id, binding) in palettes {
            if let Some(skeleton) = self
                .skeleton_pool
                .inner_mut_for(self.id)
                .get_mut(*skeleton_id)
            {
                let previous_version = skeleton.joint_matrices.version();
                if binding.prepared_version == Some(previous_version) {
                    continue;
                }
                let Some(node) = self.nodes.get(binding.node) else {
                    continue;
                };
                let root_inv = match binding.mode {
                    BindMode::Attached => node.transform.world_matrix.inverse(),
                    BindMode::Detached => binding.bind_matrix_inv,
                };
                skeleton.compute_joint_matrices(&self.nodes, root_inv);
                let version = skeleton.joint_matrices.version();
                binding.prepared_version = Some(version);
                #[cfg(feature = "scene_bench_support")]
                if let Some(sample) = profile.as_deref_mut() {
                    sample.joints_checked =
                        sample.joints_checked.saturating_add(skeleton.bones.len());
                    sample.palettes_changed = sample
                        .palettes_changed
                        .saturating_add(usize::from(previous_version != version));
                }
                // Bounds depend on the root bone's current world matrix, not
                // this mesh binding or the just-computed palette.
                if skeleton.local_bounds.is_none() {
                    skeleton.compute_local_bounds(&self.nodes);
                }
            }
        }
        self.render_preparation.skeletons_dirty = false;
        self.render_preparation.prepared_skeleton_inputs = self.skeleton_inputs();
        #[cfg(test)]
        {
            self.render_preparation.skeleton_passes += 1;
        }
        #[cfg(feature = "scene_bench_support")]
        if let Some(sample) = profile {
            sample.compute_ns = web_time::Instant::now()
                .saturating_duration_since(compute_started.unwrap())
                .as_nanos()
                .min(u128::from(u64::MAX)) as u64;
        }
    }

    /// Copies scene-level morph weights into their target meshes.
    ///
    /// Packing the GPU-facing morph uniform is deferred until a renderer owns
    /// a viable frame target, and history is committed only after submission.
    /// A scene may run multiple simulation updates before one render without
    /// consuming the two-frame velocity update window twice.
    pub fn sync_morph_weights(&mut self) {
        for (handle, weights) in &self.morph_weights {
            if weights.is_empty() {
                continue;
            }

            let weights_slice = weights.as_slice();

            if let Some(mesh) = self.meshes.inner_mut_for(self.id).get_mut(handle) {
                mesh.set_morph_target_influences(weights_slice);
            } else if let Some(node) = self.nodes.get(handle) {
                for &child_handle in &node.children {
                    // Broadcast to child nodes that have SplitPrimitiveTag
                    if self.split_primitive_tags.contains_key(child_handle)
                        && let Some(child_mesh) =
                            self.meshes.inner_mut_for(self.id).get_mut(child_handle)
                    {
                        let revision = child_mesh.morph_revision();
                        child_mesh.set_morph_target_influences(weights_slice);
                        // The renderer consumes the child mesh, while animation writes its parent.
                        if child_mesh.morph_revision() != revision {
                            self.mutation_journal
                                .record(child_handle, SceneMutationFlags::RENDERABLE);
                        }
                    }
                }
            }
        }
        self.render_preparation.morph_dirty = false;
        self.render_preparation.prepared_morph_inputs = self.morph_inputs();
        #[cfg(test)]
        {
            self.render_preparation.morph_passes += 1;
        }
    }

    pub fn main_camera_node(&self) -> Option<&Node> {
        let handle = self.active_camera?;
        self.node(handle)
    }

    // ========================================================================
    // Background API
    // ========================================================================

    /// Sets the background to a solid color.
    pub fn set_background_color(&mut self, r: f32, g: f32, b: f32) {
        self.background.set_mode(BackgroundMode::color(r, g, b));
    }

    // ========================================================================
    // High-Level Helpers (exact node editor, builder)
    // ========================================================================

    /// Returns an exact, chainable editor for the given node.
    ///
    /// Silently no-ops if the handle is stale, avoiding `unwrap()`.
    ///
    /// # Example
    ///
    /// ```rust,ignore
    /// scene.edit_node(handle)
    ///     .set_position(0.0, 3.0, 0.0)
    ///     .set_scale(2.0)
    ///     .look_at(Vec3::ZERO);
    /// ```
    pub fn edit_node(&mut self, handle: NodeHandle) -> NodeEditor<'_> {
        NodeEditor::new(self, handle)
    }

    /// Starts building a node
    pub fn build_node(&mut self, name: &str) -> NodeBuilder<'_> {
        NodeBuilder::new(self, name)
    }

    /// Finds a node by name
    pub fn find_node_by_name(&self, name: &str) -> Option<NodeHandle> {
        for (handle, node_name) in &self.names {
            if node_name.as_ref() == name {
                return Some(handle);
            }
        }
        None
    }

    /// Returns the world transform of a node.
    #[inline]
    pub fn world_transform(&self, handle: NodeHandle) -> Option<Affine3A> {
        self.nodes
            .get(handle)
            .map(|node| node.transform.world_matrix)
    }

    /// Plays a specific animation clip on the node (if an AnimationMixer is present)
    pub fn play_animation(&mut self, node_handle: NodeHandle, clip_name: &str) {
        if let Some(mixer) = self.animation_mixers.get_mut(node_handle) {
            mixer.play(clip_name);
        } else {
            log::warn!("No animation mixer found for node {node_handle:?}");
        }
    }

    /// Plays any animation on the node (used for simple cases where clip name is not important)
    pub fn play_if_any_animation(&mut self, node_handle: NodeHandle) {
        if let Some(mixer) = self.animation_mixers.get_mut(node_handle) {
            mixer
                .any_action()
                .map(myth_animation::mixer::ActionControl::play);
        } else {
            log::info!("No animation mixer found for node {node_handle:?}");
        }
    }

    // ========================================================================
    // Bounding Box Queries
    // ========================================================================

    /// Computes the world-space bounding box of a single node (not including children).
    ///
    /// `query` implements [`GeometryQuery`] to map geometry handles to local-space bounding boxes.
    fn node_world_bounds(
        &self,
        node_handle: NodeHandle,
        query: &impl crate::GeometryQuery,
    ) -> Option<myth_resources::BoundingBox> {
        let node = self.node(node_handle)?;
        if !node.visible {
            return None;
        }
        let mesh = self.meshes.get(node_handle)?;
        if !mesh.visible {
            return None;
        }

        // When there's a skeleton binding, use the skeleton's bounding box
        if let Some(skeleton_binding) = self.skins.get(node_handle)
            && let Some(skeleton) = self.skeleton_pool.get(skeleton_binding.skeleton)
        {
            return skeleton.compute_tight_world_bounds(&self.nodes);
        }

        // Otherwise compute from the geometry's static bounding box
        let local_bbox = query.get_geometry_bbox(mesh.geometry)?;
        Some(local_bbox.transform(&node.transform.world_matrix))
    }

    /// Recursively computes the world-space bounding box enclosing a node and all its descendants.
    ///
    /// `query` implements [`crate::GeometryQuery`] to map geometry handles to local-space bounding boxes.
    pub fn subtree_world_bounds(
        &self,
        node_handle: NodeHandle,
        query: &impl crate::GeometryQuery,
    ) -> Option<myth_resources::BoundingBox> {
        let mut combined_bbox = self.node_world_bounds(node_handle, query);
        let node = self.node(node_handle)?;
        for &child_handle in &node.children {
            if let Some(child_bbox) = self.subtree_world_bounds(child_handle, query) {
                combined_bbox = match combined_bbox {
                    Some(existing) => Some(existing.union(&child_bbox)),
                    None => Some(child_bbox),
                };
            }
        }

        combined_bbox
    }
}

// ============================================================================
// NodeBuilder
// ============================================================================

pub struct NodeBuilder<'a> {
    scene: &'a mut Scene,
    handle: NodeHandle,
    parent: Option<NodeHandle>,
    mesh: Option<Mesh>,
}

impl<'a> NodeBuilder<'a> {
    pub fn new(scene: &'a mut Scene, name: &str) -> Self {
        let handle = scene.create_node_with_name(name);
        Self {
            scene,
            handle,
            parent: None,
            mesh: None,
        }
    }

    #[must_use]
    pub fn with_position(self, x: f32, y: f32, z: f32) -> Self {
        if let Some(node) = self.scene.node_mut(self.handle) {
            node.transform.position = glam::Vec3::new(x, y, z);
        }
        self
    }

    #[must_use]
    pub fn with_scale(self, s: f32) -> Self {
        if let Some(node) = self.scene.node_mut(self.handle) {
            node.transform.scale = glam::Vec3::splat(s);
        }
        self
    }

    #[must_use]
    pub fn with_parent(mut self, parent: NodeHandle) -> Self {
        self.parent = Some(parent);
        self
    }

    #[must_use]
    pub fn with_mesh(mut self, mesh: Mesh) -> Self {
        self.mesh = Some(mesh);
        self
    }

    pub fn build(self) -> NodeHandle {
        let handle = self.handle;

        // Set Mesh component
        if let Some(mesh) = self.mesh {
            self.scene.set_mesh(handle, mesh);
        }

        // Handle parent-child relationship
        if let Some(parent) = self.parent {
            self.scene.attach(handle, parent);
        } else {
            self.scene.root_nodes.push(handle);
        }

        handle
    }
}

// ============================================================================
// AnimationTarget Implementation
// ============================================================================

impl AnimationTarget for Scene {
    fn node_children(&self, handle: NodeHandle) -> Option<Vec<NodeHandle>> {
        self.nodes.get(handle).map(|n| n.children().to_vec())
    }

    fn node_name(&self, handle: NodeHandle) -> Option<String> {
        self.names.get(handle).map(|n| n.as_ref().to_string())
    }

    fn node_transform(&self, handle: NodeHandle) -> Option<Transform> {
        self.nodes.get(handle).map(|n| n.transform)
    }

    fn set_node_position(&mut self, handle: NodeHandle, position: Vec3) {
        self.set_node_position_tracked(handle, position);
    }

    fn set_node_rotation(&mut self, handle: NodeHandle, rotation: Quat) {
        self.set_node_rotation_tracked(handle, rotation);
    }

    fn set_node_scale(&mut self, handle: NodeHandle, scale: Vec3) {
        self.set_node_scale_tracked(handle, scale);
    }

    fn mark_node_dirty(&mut self, _handle: NodeHandle) {
        // AnimationMixer invokes this compatibility hook unconditionally
        // after its setters. The narrow setters above already schedule an
        // exact dirty root when TRS really changes, so recording/scheduling
        // here would turn paused or constant animation into false per-frame
        // RenderWorld work. It must be a no-op for Scene: even setting the
        // legacy Transform force bit would defer false work into a later full
        // or independently scheduled traversal.
    }

    fn has_rest_transform(&self, handle: NodeHandle) -> bool {
        self.rest_transforms.contains_key(handle)
    }

    fn rest_transform(&self, handle: NodeHandle) -> Option<Transform> {
        self.rest_transforms.get(handle).copied()
    }

    fn store_rest_transform(&mut self, handle: NodeHandle, transform: Transform) {
        self.rest_transforms.insert(handle, transform);
    }

    fn morph_weights_mut(&mut self, handle: NodeHandle) -> &mut Vec<f32> {
        self.render_preparation.morph_dirty = true;
        self.record_render_mutation(handle, SceneMutationFlags::RENDERABLE);
        self.morph_weights
            .inner_mut_for(self.id)
            .entry(handle)
            .unwrap()
            .or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Mat4;
    use myth_resources::{GeometryHandle, MaterialHandle};
    use slotmap::KeyData;

    #[test]
    fn tracked_affine_override_keeps_hierarchy_skin_palette_and_trs_restore_exact() {
        let mut scene = Scene::new();
        let parent = scene.add_node(Node::new());
        let bone = scene.add_to_parent(Node::new(), parent);
        let child = scene.add_to_parent(Node::new(), bone);
        scene.edit_node_transform(parent, |t| {
            t.scale = Vec3::new(2.0, 3.0, 0.5);
            t.rotation = Quat::from_rotation_y(0.7);
            t.position = Vec3::new(4.0, 2.0, -3.0);
        });
        scene.edit_node_transform(bone, |t| t.position = Vec3::Y);
        scene.edit_node_transform(child, |t| t.position = Vec3::X);
        let skeleton = scene.add_skeleton(Skeleton::new(
            "affine hierarchy",
            vec![bone, child],
            vec![Affine3A::IDENTITY; 2],
            0,
        ));
        let mesh = scene.add_mesh(Mesh::new(
            GeometryHandle::from(KeyData::from_ffi(0x0000_0001_0000_0001)),
            MaterialHandle::from(KeyData::from_ffi(0x0000_0001_0000_0002)),
        ));
        scene.bind_skeleton(mesh, skeleton, BindMode::Attached);
        scene.prepare_render();
        let parent_world = scene.world_transform(parent).unwrap();
        let desired = Affine3A::from_scale_rotation_translation(
            Vec3::new(1.3, 0.8, 1.7),
            Quat::from_rotation_z(0.4),
            Vec3::new(8.0, 6.0, 2.0),
        );
        let correction = parent_world.inverse() * desired;
        let cursor = scene.render_mutations().cursor;
        assert!(scene.acknowledge_render_mutations(cursor));
        assert!(scene.set_node_local_affine_override(bone, Some(correction)));
        assert!(!scene.set_node_local_affine_override(bone, Some(correction)));
        assert!(
            scene
                .render_mutations()
                .entries
                .iter()
                .any(|entry| entry.flags.contains(SceneMutationFlags::TRANSFORM))
        );
        scene.prepare_render();
        let descendant = desired * Affine3A::from_translation(Vec3::X);
        assert!(
            scene
                .world_transform(bone)
                .unwrap()
                .abs_diff_eq(desired, 1e-5)
        );
        assert!(
            scene
                .world_transform(child)
                .unwrap()
                .abs_diff_eq(descendant, 1e-5)
        );
        assert!(
            scene.skeleton_pool[skeleton].joint_matrices.read()[1]
                .abs_diff_eq(Mat4::from(descendant), 1e-5)
        );
        assert_eq!(scene.node(bone).unwrap().transform.position, Vec3::Y);
        scene.set_node_local_affine_override(bone, None);
        scene.prepare_render();
        assert!(
            scene
                .world_transform(bone)
                .unwrap()
                .abs_diff_eq(parent_world * Affine3A::from_translation(Vec3::Y), 1e-5)
        );
        scene.set_node_local_affine_override(bone, Some(correction));
        scene.prepare_render();
        scene.edit_node_transform(bone, |t| t.position = Vec3::Y * 2.0);
        scene.prepare_render();
        assert!(
            scene
                .node(bone)
                .unwrap()
                .transform
                .local_affine_override()
                .is_none()
        );
        assert!(scene.world_transform(bone).unwrap().abs_diff_eq(
            parent_world * Affine3A::from_translation(Vec3::Y * 2.0),
            1e-5
        ));
    }

    fn prepared_pose_scene() -> (Scene, NodeHandle, NodeHandle, SkeletonKey) {
        let mut scene = Scene::new();
        let geometry = GeometryHandle::from(KeyData::from_ffi(0x0000_0001_0000_0001));
        let material = MaterialHandle::from(KeyData::from_ffi(0x0000_0001_0000_0002));
        let mut mesh = Mesh::new(geometry, material);
        mesh.init_morph_targets(2, 1);
        let mesh_node = scene.add_mesh(mesh);
        let bone = scene.add_node(Node::new());
        let skeleton = scene.add_skeleton(Skeleton::new(
            "publication pose",
            vec![bone],
            vec![Affine3A::IDENTITY],
            0,
        ));
        scene.bind_skeleton(mesh_node, skeleton, BindMode::Attached);
        scene.set_morph_weights(mesh_node, vec![0.25, 0.75]);
        scene.prepare_render();
        (scene, mesh_node, bone, skeleton)
    }

    #[test]
    fn publication_reuses_prepared_pose_for_all_views_without_another_pass() {
        let (mut scene, _, _, skeleton) = prepared_pose_scene();
        let joint_version = scene.skeleton_pool[skeleton].joint_matrices.version();
        let skeleton_passes = scene.render_preparation.skeleton_passes;
        let morph_passes = scene.render_preparation.morph_passes;

        for _ in 0..120 {
            let publication = scene.published_frame_sequence;
            let origin_initialized = scene.world_origin_initialized;
            let pending = !scene.render_mutations().entries.is_empty();
            for _ in 0..3 {
                scene.flush_render_state();
                assert_eq!(scene.published_frame_sequence, publication);
                assert_eq!(scene.world_origin_initialized, origin_initialized);
                assert_eq!(!scene.render_mutations().entries.is_empty(), pending);
                assert_eq!(scene.render_preparation.skeleton_passes, skeleton_passes);
                assert_eq!(scene.render_preparation.morph_passes, morph_passes);
            }
            let frame = scene.publish_frame();
            assert_eq!(frame.id().publication(), publication + 1);
            let first_view = frame.scene();
            let second_view = frame.scene();
            assert!(std::ptr::eq(first_view, second_view));
            assert_eq!(
                first_view.render_preparation.skeleton_passes,
                skeleton_passes
            );
            assert_eq!(second_view.render_preparation.morph_passes, morph_passes);
            assert_eq!(
                second_view.skeleton_pool[skeleton].joint_matrices.version(),
                joint_version
            );
        }
    }

    #[test]
    fn publication_refreshes_late_bones_even_after_an_earlier_transform_flush() {
        let (mut scene, _, bone, skeleton) = prepared_pose_scene();
        scene.update(&Input::default(), 0.0);
        // Start from an acknowledged scene: the initial full-rebuild sentinel
        // need not retain per-node entries. The following late edit must have
        // its own incremental frontier which a render-only flush cannot consume.
        let initial_frontier = scene.render_mutations().cursor;
        assert!(scene.acknowledge_render_mutations(initial_frontier));
        assert!(!scene.render_mutations().requires_full_rebuild);
        let prepared_passes = scene.render_preparation.skeleton_passes;
        let morph_passes = scene.render_preparation.morph_passes;

        for (index, x) in [3.0, 6.0].into_iter().enumerate() {
            scene.edit_node(bone).set_position(x, 0.0, 0.0);
            if index == 1 {
                // Engine camera queries can already have flushed the hierarchy.
                // The subsequent clean flush must not lose pending joint work.
                assert_eq!(scene.flush_dirty_world_matrices().changed_world_matrices, 1);
                assert_eq!(scene.flush_dirty_world_matrices().changed_world_matrices, 0);
            }
            let publication = scene.published_frame_sequence;
            scene.flush_render_state();
            let previous = scene.node(bone).unwrap().transform.previous_world_matrix;
            assert_ne!(previous, scene.node(bone).unwrap().transform.world_matrix);
            assert_eq!(
                scene.render_preparation.skeleton_passes,
                prepared_passes + index as u64 + 1
            );
            let joint_version = scene.skeleton_pool[skeleton].joint_matrices.version();
            for _ in 0..3 {
                scene.flush_render_state();
                assert_eq!(
                    scene.node(bone).unwrap().transform.previous_world_matrix,
                    previous
                );
                assert_eq!(
                    scene.render_preparation.skeleton_passes,
                    prepared_passes + index as u64 + 1
                );
                assert_eq!(
                    scene.skeleton_pool[skeleton].joint_matrices.version(),
                    joint_version
                );
                assert_eq!(scene.published_frame_sequence, publication);
                assert!(
                    !scene.render_mutations().entries.is_empty(),
                    "flush must not acknowledge the late edit"
                );
            }
            let frame = scene.publish_frame();
            assert_eq!(frame.id().publication(), publication + 1);
            let published = frame.scene();
            assert_eq!(
                published.skeleton_pool[skeleton].joint_matrices.read()[0]
                    .w_axis
                    .truncate(),
                Vec3::new(x, 0.0, 0.0)
            );
            assert_eq!(
                published.render_preparation.skeleton_passes,
                prepared_passes + index as u64 + 1
            );
            assert_eq!(published.render_preparation.morph_passes, morph_passes);
            let version = published.skeleton_pool[skeleton].joint_matrices.version();
            assert_eq!(
                frame.scene().skeleton_pool[skeleton]
                    .joint_matrices
                    .version(),
                version
            );
        }
    }

    #[cfg(feature = "scene_bench_support")]
    #[test]
    fn simulation_updates_only_palettes_whose_pose_or_buffer_changed() {
        let (mut scene, mesh, joint, attached) = prepared_pose_scene();
        let parent = scene.add_node(Node::new());
        scene.attach(joint, parent);
        let mut bind = |joint, mode| {
            let mesh = scene.add_node(Node::new());
            let skeleton = scene.add_skeleton(Skeleton::new(
                "single joint",
                vec![joint],
                vec![Affine3A::IDENTITY],
                0,
            ));
            scene.bind_skeleton(mesh, skeleton, mode);
            skeleton
        };
        let detached = bind(joint, BindMode::Detached);
        let independent = bind(parent, BindMode::Detached);
        let update = |scene: &mut Scene| {
            scene.update(&Input::default(), 0.0);
            scene
                .latest_scene_update_timings()
                .unwrap()
                .skeletons
                .joints_checked
        };
        let translation = |scene: &Scene, key: SkeletonKey| {
            scene.skeleton_pool[key].joint_matrices.read()[0]
                .w_axis
                .truncate()
        };
        assert_eq!(update(&mut scene), 3);
        assert_eq!(update(&mut scene), 0);

        scene.edit_node_transform(joint, |t| t.position = Vec3::X);
        assert_eq!(update(&mut scene), 2);
        assert_eq!(translation(&scene, attached), Vec3::X);
        assert_eq!(translation(&scene, detached), Vec3::X);
        assert_eq!(translation(&scene, independent), Vec3::ZERO);

        scene.edit_node_transform(mesh, |t| t.position = Vec3::Y);
        assert_eq!(update(&mut scene), 1);
        assert_eq!(translation(&scene, attached), Vec3::X - Vec3::Y);
        assert_eq!(translation(&scene, detached), Vec3::X);

        scene.edit_node_transform(parent, |t| t.position = Vec3::Z);
        scene.flush_dirty_world_matrices();
        assert_eq!(update(&mut scene), 3);
        assert_eq!(translation(&scene, attached), Vec3::X + Vec3::Z - Vec3::Y);
        assert_eq!(translation(&scene, detached), Vec3::X + Vec3::Z);
        assert_eq!(translation(&scene, independent), Vec3::Z);

        // Mutable storage can replace the joint list without any transforms moving.
        scene.skeleton_pool.get_mut(detached).unwrap().bones[0] = mesh;
        update(&mut scene);
        assert_eq!(translation(&scene, detached), Vec3::Y);

        // A source-frame reader can edit the public derived buffer directly.
        scene.skeleton_pool[independent].joint_matrices.write()[0] = glam::Mat4::IDENTITY;
        assert_eq!(update(&mut scene), 1);
        assert_eq!(translation(&scene, independent), Vec3::Z);
    }

    #[test]
    fn skeleton_update_reuses_the_last_live_palette_binding() {
        let (mut scene, first, _, skeleton) = prepared_pose_scene();
        let second = scene.add_node(Node::new());
        scene.bind_skeleton(second, skeleton, BindMode::Attached);
        for (mesh, translation) in [(first, Vec3::X), (second, Vec3::Y)] {
            let binding = scene.skins.get_mut(mesh).unwrap();
            binding.bind_mode = BindMode::Detached;
            binding.bind_matrix_inv = Affine3A::from_translation(translation);
        }
        let last = scene.skins.iter().last().unwrap().0;
        let (last_translation, previous_translation) = if last == first {
            (Vec3::X, Vec3::Y)
        } else {
            (Vec3::Y, Vec3::X)
        };
        let matrix_translation = |scene: &Scene| {
            scene.skeleton_pool[skeleton].joint_matrices.read()[0]
                .w_axis
                .truncate()
        };

        scene.update_skeletons();
        assert_eq!(matrix_translation(&scene), last_translation);
        assert!(!scene.refresh_skin_layout());
        scene.update_skeletons();
        assert_eq!(matrix_translation(&scene), last_translation);

        // Raw node removal leaves its binding in place. It must stop winning
        // even though the raw skin storage itself has not changed.
        scene.nodes.remove(last);
        scene.update_skeletons();
        assert_eq!(matrix_translation(&scene), previous_translation);
        assert!(!scene.refresh_skin_layout());
    }

    #[test]
    fn publication_tracks_skin_bounds_root_changes() {
        let (mut scene, mesh, root_a, skeleton_a) = prepared_pose_scene();
        let root_b = scene.add_node(Node::new());
        let root_c = scene.add_node(Node::new());
        let skeleton_b = scene.add_skeleton(Skeleton::new(
            "alternate root",
            vec![root_b],
            vec![Affine3A::IDENTITY],
            0,
        ));
        let assert_root = |scene: &mut Scene, expected: NodeHandle| {
            let frame = scene.publish_frame();
            let mut roots = frame.scene().skin_bounds_dependencies().unwrap();
            assert_eq!(roots.next(), Some((expected, &[mesh][..])));
            assert_eq!(roots.next(), None);
        };

        assert_root(&mut scene, root_a);
        scene.bind_skeleton(mesh, skeleton_b, BindMode::Attached);
        assert!(scene.skin_bounds_dependencies().is_none());
        assert_root(&mut scene, root_b);

        scene.skeleton_pool.get_mut(skeleton_b).unwrap().bones[0] = root_c;
        assert!(scene.skin_bounds_dependencies().is_none());
        assert_root(&mut scene, root_c);

        scene.bind_skeleton(root_c, skeleton_a, BindMode::Attached);
        {
            let frame = scene.publish_frame();
            assert!(frame.scene().skin_bounds_dependencies().is_none());
        }
        scene.remove_nodes(&[root_c]);
        scene.remove_nodes(&[mesh]);
        let frame = scene.publish_frame();
        assert!(
            frame
                .scene()
                .skin_bounds_dependencies()
                .unwrap()
                .next()
                .is_none()
        );
    }

    #[test]
    fn publication_refreshes_raw_skin_and_skeleton_edits_on_clean_nodes() {
        let (mut scene, mesh, _, skeleton) = prepared_pose_scene();
        let binding = scene.skins.get_mut(mesh).unwrap();
        binding.bind_mode = BindMode::Detached;
        binding.bind_matrix_inv = Affine3A::from_translation(Vec3::X * 2.0);
        {
            let frame = scene.publish_frame();
            assert_eq!(
                frame.scene().skeleton_pool[skeleton].joint_matrices.read()[0]
                    .w_axis
                    .truncate(),
                Vec3::X * 2.0
            );
        }
        scene
            .skeleton_pool
            .get_mut(skeleton)
            .unwrap()
            .inverse_bind_matrices[0] = Affine3A::from_translation(Vec3::X * 4.0);
        let frame = scene.publish_frame();
        assert_eq!(
            frame.scene().skeleton_pool[skeleton].joint_matrices.read()[0]
                .w_axis
                .truncate(),
            Vec3::X * 6.0
        );
    }

    #[test]
    fn publication_refreshes_late_morph_components_and_replaced_meshes() {
        let (mut scene, mesh, _, _) = prepared_pose_scene();
        scene.update(&Input::default(), 0.0);
        // Start from an acknowledged scene: the initial full-rebuild sentinel
        // need not retain per-node entries. The following late edit must have
        // its own incremental frontier which a render-only flush cannot consume.
        let initial_frontier = scene.render_mutations().cursor;
        assert!(scene.acknowledge_render_mutations(initial_frontier));
        assert!(!scene.render_mutations().requires_full_rebuild);
        let skeleton_passes = scene.render_preparation.skeleton_passes;
        let morph_passes = scene.render_preparation.morph_passes;
        scene
            .morph_weights_mut(mesh)
            .unwrap()
            .copy_from_slice(&[0.8, 0.2]);
        let publication = scene.published_frame_sequence;
        for _ in 0..3 {
            scene.flush_render_state();
            assert_eq!(
                scene.mesh(mesh).unwrap().morph_target_influences(),
                &[0.8, 0.2]
            );
            assert_eq!(scene.render_preparation.morph_passes, morph_passes + 1);
            assert_eq!(scene.render_preparation.skeleton_passes, skeleton_passes);
            assert_eq!(scene.published_frame_sequence, publication);
            assert!(
                !scene.render_mutations().entries.is_empty(),
                "flush must not consume morph mutations"
            );
        }
        {
            let frame = scene.publish_frame();
            assert_eq!(
                frame.scene().mesh(mesh).unwrap().morph_target_influences(),
                &[0.8, 0.2]
            );
            assert_eq!(
                frame.scene().render_preparation.morph_passes,
                morph_passes + 1
            );
            assert_eq!(
                frame.scene().render_preparation.skeleton_passes,
                skeleton_passes
            );
        }

        // The low-level public storage boundary is detected independently of
        // tracked mutation APIs and the render journal acknowledgement.
        scene
            .morph_weights
            .get_mut(mesh)
            .unwrap()
            .copy_from_slice(&[0.6, 0.4]);
        {
            let frame = scene.publish_frame();
            assert_eq!(
                frame.scene().mesh(mesh).unwrap().morph_target_influences(),
                &[0.6, 0.4]
            );
        }
        AnimationTarget::morph_weights_mut(&mut scene, mesh).copy_from_slice(&[0.4, 0.6]);
        {
            let frame = scene.publish_frame();
            assert_eq!(
                frame.scene().mesh(mesh).unwrap().morph_target_influences(),
                &[0.4, 0.6]
            );
        }

        let geometry = GeometryHandle::from(KeyData::from_ffi(0x0000_0001_0000_0001));
        let material = MaterialHandle::from(KeyData::from_ffi(0x0000_0001_0000_0002));
        let mut replacement = Mesh::new(geometry, material);
        replacement.init_morph_targets(2, 1);
        scene.set_mesh(mesh, replacement);
        let frame = scene.publish_frame();
        assert_eq!(
            frame.scene().mesh(mesh).unwrap().morph_target_influences(),
            &[0.4, 0.6]
        );
    }

    #[test]
    fn publication_refreshes_split_morph_targets_after_identity_reparenting() {
        let (mut scene, mesh, _, _) = prepared_pose_scene();
        scene.morph_weights.remove(mesh);
        let first_parent = scene.add_node(Node::new());
        let second_parent = scene.add_node(Node::new());
        scene.set_morph_weights(first_parent, vec![0.1, 0.9]);
        scene.set_morph_weights(second_parent, vec![0.9, 0.1]);
        scene.split_primitive_tags.insert(mesh, SplitPrimitiveTag);
        scene.attach(mesh, first_parent);
        scene.prepare_render();
        assert_eq!(
            scene.mesh(mesh).unwrap().morph_target_influences(),
            &[0.1, 0.9]
        );

        scene.attach(mesh, second_parent);
        assert_eq!(scene.flush_dirty_world_matrices().changed_world_matrices, 0);
        let frame = scene.publish_frame();
        assert_eq!(
            frame.scene().mesh(mesh).unwrap().morph_target_influences(),
            &[0.9, 0.1]
        );
    }

    #[test]
    fn publication_refreshes_late_environment_defines() {
        let mut scene = Scene::new();
        scene.prepare_render();
        let texture = myth_resources::TextureHandle::from(KeyData::from_ffi(0x0000_0001_0000_0001));
        scene.environment.set_env_map(Some(texture));
        {
            let frame = scene.publish_frame();
            assert!(frame.scene().shader_defines().contains("HAS_ENV_MAP"));
        }
        scene
            .environment
            .set_env_map(None::<myth_resources::TextureHandle>);
        let frame = scene.publish_frame();
        assert!(!frame.scene().shader_defines().contains("HAS_ENV_MAP"));
    }

    #[test]
    fn inserting_camera_on_clean_node_initializes_its_published_pose() {
        let mut scene = Scene::new();
        let parent = scene.add_node(Node::new());
        let child = scene.add_to_parent(Node::new(), parent);
        scene.edit_node(parent).set_position(3.0, 0.0, -4.0);
        scene.edit_node(child).set_position(0.0, 2.0, 0.0);
        scene.prepare_render();
        let expected_world = scene.world_transform(child).unwrap();

        scene.set_camera(child, Camera::new_perspective(45.0, 1.5, 0.1));
        assert_eq!(
            scene.camera(child).unwrap().sample().world_matrix(),
            expected_world
        );
        // Consume the earlier preparation's diagnostics, then verify that
        // publication need not visit an otherwise clean transform hierarchy.
        scene.flush_dirty_world_matrices();
        let frame = scene.publish_frame();
        assert_eq!(frame.scene().last_transform_update_stats().visited_nodes, 0);
        assert_eq!(
            frame.scene().camera(child).unwrap().sample().world_matrix(),
            expected_world
        );
        drop(frame);

        // The insertion does not suppress pending transform updates either.
        scene.edit_node(child).set_position(0.0, 5.0, 0.0);
        scene.set_camera(child, Camera::new_perspective(50.0, 1.0, 0.1));
        let frame = scene.publish_frame();
        assert_eq!(
            Vec3::from(
                frame
                    .scene()
                    .camera(child)
                    .unwrap()
                    .sample()
                    .world_matrix()
                    .translation
            ),
            Vec3::new(3.0, 5.0, -4.0)
        );
    }

    #[test]
    fn replacing_camera_on_clean_node_rebinds_the_new_camera_pose() {
        let mut scene = Scene::new();
        let node = scene.add_node(Node::new());
        scene.edit_node(node).set_position(5.0, 3.0, -2.0);
        scene.set_camera(node, Camera::new_perspective(45.0, 1.5, 0.1));
        scene.prepare_render();
        let expected_world = scene.world_transform(node).unwrap();
        let previous_source = scene.camera(node).unwrap().sample().source_id;

        let mut replacement = Camera::new_orthographic(2.0, 1.0, 0.1, 100.0);
        replacement.update_view_projection(&Affine3A::from_translation(Vec3::splat(20.0)));
        scene.set_camera(node, replacement);
        scene.flush_dirty_world_matrices();
        let frame = scene.publish_frame();
        let sample = frame.scene().camera(node).unwrap().sample();
        assert_ne!(sample.source_id, previous_source);
        assert_eq!(sample.projection_type, crate::ProjectionType::Orthographic);
        assert_eq!(sample.world_matrix(), expected_world);
        assert_eq!(
            sample.view_matrix(),
            glam::Mat4::from(expected_world).inverse()
        );
        assert_eq!(frame.scene().last_transform_update_stats().visited_nodes, 0);
    }

    #[test]
    fn prepare_render_refreshes_world_transforms_without_executing_logic() {
        use myth_animation::{
            AnimationAction, AnimationClip, ClipBinding, InterpolationMode, KeyframeTrack, Rig,
            TargetPath, Track, TrackBinding, TrackData, TrackMeta,
        };
        let mut scene = Scene::new();
        let parent = scene.add_node(Node::new());
        let child = scene.add_to_parent(Node::new(), parent);
        let clip = std::sync::Arc::new(AnimationClip::new(
            "render must not sample".into(),
            vec![Track {
                meta: TrackMeta {
                    path: vec!["child".into()],
                    target: TargetPath::Translation,
                },
                data: TrackData::Vector3(KeyframeTrack::new(
                    vec![0., 1.],
                    vec![Vec3::ZERO, Vec3::Y * 10.],
                    InterpolationMode::Linear,
                )),
            }],
        ));
        let mut action = AnimationAction::new(clip);
        action.time = 0.25;
        action.clip_binding = ClipBinding {
            bindings: vec![TrackBinding {
                track_index: 0,
                bone_index: 0,
                target: TargetPath::Translation,
            }],
        };
        let mut mixer = AnimationMixer::new();
        mixer.set_rig(Rig {
            bones: vec![child],
            bone_paths: vec![vec!["child".into()]],
        });
        mixer.add_action(action);
        mixer.play("render must not sample");
        scene.animation_mixers.insert(child, mixer);
        let calls = std::sync::Arc::new(AtomicU32::new(0));
        let callback_calls = calls.clone();
        scene.on_update(move |_, _, _| {
            callback_calls.fetch_add(1, Ordering::Relaxed);
        });
        scene.edit_node(parent).set_position(3.0, 0.0, 0.0);
        scene.edit_node(child).set_position(0.0, 2.0, 0.0);

        scene.prepare_render();
        assert_eq!(calls.load(Ordering::Relaxed), 0);
        let position = Vec3::from(scene.world_transform(child).unwrap().translation);
        assert!(position.abs_diff_eq(Vec3::new(3.0, 2.0, 0.0), f32::EPSILON));

        scene.edit_node(parent).set_position(5.0, 0.0, 0.0);
        scene.flush_render_state();
        let previous = scene.node(child).unwrap().transform.previous_world_matrix;
        let publication = scene.published_frame_sequence;
        for _ in 0..3 {
            scene.flush_render_state();
            assert_eq!(calls.load(Ordering::Relaxed), 0);
            assert_eq!(
                scene.animation_mixers[child]
                    .get_action("render must not sample")
                    .unwrap()
                    .time,
                0.25
            );
            assert_eq!(scene.animation_mixers[child].time, 0.);
            assert_eq!(scene.node(child).unwrap().transform.position, Vec3::Y * 2.);
            assert_eq!(
                scene.node(child).unwrap().transform.previous_world_matrix,
                previous
            );
            assert_eq!(scene.published_frame_sequence, publication);
        }
        let position = Vec3::from(scene.world_transform(child).unwrap().translation);
        assert!(position.abs_diff_eq(Vec3::new(5.0, 2.0, 0.0), f32::EPSILON));

        // The normal simulation entry point still dispatches the callback
        // and evaluates the enabled action even at zero delta.
        scene.update(&Input::default(), 0.0);
        assert_eq!(calls.load(Ordering::Relaxed), 1);
        assert!(
            scene
                .node(child)
                .unwrap()
                .transform
                .position
                .abs_diff_eq(Vec3::Y * 2.5, 1e-5)
        );
    }

    #[test]
    fn prepare_render_tracks_environment_shader_define_presence() {
        let mut scene = Scene::new();
        let texture = myth_resources::TextureHandle::from(KeyData::from_ffi(0x0000_0001_0000_0001));
        scene.prepare_render();
        assert!(!scene.shader_defines().contains("HAS_ENV_MAP"));

        scene.environment.set_env_map(Some(texture));
        scene.prepare_render();
        assert!(scene.shader_defines().contains("HAS_ENV_MAP"));

        scene
            .environment
            .set_env_map(None::<myth_resources::TextureHandle>);
        scene.prepare_render();
        assert!(!scene.shader_defines().contains("HAS_ENV_MAP"));
    }

    #[test]
    fn feature_content_queries_are_available_for_empty_scenes() {
        let scene = Scene::new();
        assert!(!scene.has_gaussian_assets());
        assert!(!scene.has_debug_view_overrides());
    }

    #[cfg(feature = "3dgs")]
    #[test]
    fn gaussian_content_query_tracks_component_presence() {
        let mut scene = Scene::new();
        let node = scene.add_gaussian_asset("cloud", GaussianAssetHandle::default());
        assert!(scene.has_gaussian_assets());
        scene.remove_node(node);
        assert!(!scene.has_gaussian_assets());
    }

    #[cfg(feature = "debug_view")]
    #[test]
    fn debug_view_content_query_detects_disabled_mode_with_custom_scale() {
        let mut scene = Scene::new();
        let node = scene.add_node(Node::new());
        scene.set_camera(node, Camera::new_perspective(60.0, 1.0, 0.1));
        assert!(!scene.has_debug_view_overrides());
        scene.camera_mut(node).unwrap().debug_view.custom_scale = 42.0;
        assert!(scene.has_debug_view_overrides());
        scene.camera_mut(node).unwrap().debug_view = crate::camera::DebugViewSettings::default();
        scene.camera_mut(node).unwrap().debug_view.mode = crate::camera::DebugViewMode::Depth;
        assert!(scene.has_debug_view_overrides());
        scene.remove_node(node);
        assert!(!scene.has_debug_view_overrides());
    }

    #[test]
    fn helper_batch_edits_leave_scene_mutation_authority_unchanged() {
        let mut scene = Scene::new();
        let initial = scene.render_mutations().cursor;
        assert!(scene.acknowledge_render_mutations(initial));
        let clean = scene.render_mutations().cursor;
        let mut batch = HelperBatch::default();
        batch.line(Vec3::ZERO, Vec3::X, glam::Vec4::ONE, 3.0);

        scene.replace_helper_batches(vec![batch]);
        assert_eq!(scene.helper_batches()[0].primitives.len(), 1);
        let count = scene.edit_helper_batches(|batches| {
            batches[0].enabled = false;
            batches.len()
        });
        assert_eq!(count, 1);
        assert!(!scene.helper_batches()[0].enabled);
        assert_eq!(scene.render_mutations().cursor, clean);
        assert!(scene.render_mutations().entries.is_empty());

        scene.clear_helper_batches();
        assert!(scene.helper_batches().is_empty());
        assert_eq!(scene.render_mutations().cursor, clean);
    }

    #[test]
    fn simulation_sync_does_not_consume_render_morph_window() {
        let mut scene = Scene::new();
        let geometry = GeometryHandle::from(KeyData::from_ffi(0x0000_0001_0000_0001));
        let material = MaterialHandle::from(KeyData::from_ffi(0x0000_0001_0000_0002));
        let mut mesh = Mesh::new(geometry, material);
        mesh.init_morph_targets(1, 1);
        let node = scene.add_mesh(mesh);
        scene.set_morph_weights(node, vec![1.0]);

        // Multiple simulation ticks before one render only synchronize the
        // target value; they must not latch the render-frame history.
        scene.sync_morph_weights();
        scene.sync_morph_weights();

        let mesh = scene.meshes.get_mut(node).expect("test mesh missing");
        mesh.update_morph_uniforms();
        let (first_current, first_previous) = {
            let uniforms = mesh.morph_uniforms();
            (uniforms.weights[0].x, uniforms.prev_weights[0].x)
        };
        assert!((first_current - 1.0).abs() <= f32::EPSILON);
        assert!(first_previous.abs() <= f32::EPSILON);

        scene.sync_morph_weights();
        let mesh = scene.meshes.get_mut(node).expect("test mesh missing");
        mesh.update_morph_uniforms();
        let second_previous = mesh.morph_uniforms().prev_weights[0].x;
        assert!((second_previous - 1.0).abs() <= f32::EPSILON);
    }

    #[cfg(feature = "3dgs")]
    #[test]
    fn gaussian_instance_edits_are_tracked_and_removed_with_the_node() {
        let mut scene = Scene::new();
        let cloud = GaussianAssetHandle::from(slotmap::KeyData::from_ffi(0x0000_0001_0000_0001));
        let node = scene.add_gaussian_asset("cloud", cloud);

        assert_eq!(scene.gaussian_asset(node), Some(cloud));
        assert_eq!(
            scene.gaussian_instance(node),
            Some(&GaussianInstance::new(cloud))
        );

        let initial = scene.render_mutations().cursor;
        assert!(scene.acknowledge_render_mutations(initial));

        let radial = crate::GaussianRadialReveal::new(Vec3::ZERO, 10.0).unwrap();
        scene
            .edit_gaussian_presentation(node, |presentation| {
                presentation.reveal = crate::GaussianReveal::Radial(radial);
            })
            .unwrap();
        let changed = scene.render_mutations();
        assert_eq!(changed.entries.len(), 1);
        assert!(
            changed.entries[0]
                .flags
                .contains(SceneMutationFlags::RENDERABLE)
        );

        let changed_cursor = changed.cursor;
        assert!(scene.acknowledge_render_mutations(changed_cursor));
        scene
            .edit_gaussian_presentation(node, |presentation| {
                presentation.reveal = crate::GaussianReveal::Radial(radial);
            })
            .unwrap();
        assert!(scene.render_mutations().entries.is_empty());

        let native_surface = crate::GaussianNativeSurfaceSettings::max_density_plane();
        assert!(scene.set_gaussian_native_surface(node, native_surface));
        assert_eq!(scene.gaussian_native_surface(node), Some(&native_surface));
        let native_cursor = scene.render_mutations().cursor;
        assert!(scene.acknowledge_render_mutations(native_cursor));
        assert!(!scene.set_gaussian_native_surface(node, native_surface));
        assert!(scene.render_mutations().entries.is_empty());

        assert_eq!(scene.gaussian_cast_shadows(node), Some(false));
        assert!(scene.set_gaussian_cast_shadows(node, true));
        assert_eq!(scene.gaussian_cast_shadows(node), Some(true));
        let cast_cursor = scene.render_mutations().cursor;
        let cast_mutations = scene.render_mutations();
        assert_eq!(cast_mutations.entries.len(), 1);
        assert!(
            cast_mutations.entries[0]
                .flags
                .contains(SceneMutationFlags::RENDERABLE)
        );
        assert!(scene.acknowledge_render_mutations(cast_cursor));
        assert!(!scene.set_gaussian_cast_shadows(node, true));
        assert!(scene.render_mutations().entries.is_empty());

        scene.remove_node(node);

        assert!(scene.gaussian_asset(node).is_none());
        assert!(!scene.gaussian_instances.contains_key(node));
    }

    #[cfg(feature = "3dgs")]
    #[test]
    fn node_editor_shadow_flags_update_mesh_and_gaussian_together() {
        let mut scene = Scene::new();
        let geometry = GeometryHandle::from(KeyData::from_ffi(0x0000_0001_0000_0001));
        let material = MaterialHandle::from(KeyData::from_ffi(0x0000_0001_0000_0002));
        let cloud = GaussianAssetHandle::from(KeyData::from_ffi(0x0000_0001_0000_0003));
        let node = scene.add_mesh(Mesh::new(geometry, material));
        scene.set_gaussian_asset(node, cloud);
        let initial = scene.render_mutations().cursor;
        assert!(scene.acknowledge_render_mutations(initial));

        scene.edit_node(node).set_shadows(false, true);

        assert!(!scene.meshes.get(node).unwrap().cast_shadows);
        assert!(scene.meshes.get(node).unwrap().receive_shadows);
        assert_eq!(scene.gaussian_cast_shadows(node), Some(false));
        assert!(
            scene
                .gaussian_native_material(node)
                .unwrap()
                .receive_shadows()
        );
        let mutations = scene.render_mutations();
        assert_eq!(mutations.entries.len(), 1);
        assert!(
            mutations.entries[0]
                .flags
                .contains(SceneMutationFlags::RENDERABLE)
        );
        assert!(scene.acknowledge_render_mutations(mutations.cursor));

        scene.edit_node(node).set_cast_shadows(true);

        assert!(scene.meshes.get(node).unwrap().cast_shadows);
        assert!(scene.meshes.get(node).unwrap().receive_shadows);
        assert_eq!(scene.gaussian_cast_shadows(node), Some(true));
        assert!(
            scene
                .gaussian_native_material(node)
                .unwrap()
                .receive_shadows()
        );
        let mutations = scene.render_mutations();
        assert_eq!(mutations.entries.len(), 1);
        assert!(
            mutations.entries[0]
                .flags
                .contains(SceneMutationFlags::RENDERABLE)
        );
        assert!(scene.acknowledge_render_mutations(mutations.cursor));

        scene.edit_node(node).set_cast_shadows(true);
        assert!(scene.render_mutations().entries.is_empty());

        scene.edit_node(node).set_shadows(false, false);

        assert!(!scene.meshes.get(node).unwrap().cast_shadows);
        assert!(!scene.meshes.get(node).unwrap().receive_shadows);
        assert_eq!(scene.gaussian_cast_shadows(node), Some(false));
        assert!(
            !scene
                .gaussian_native_material(node)
                .unwrap()
                .receive_shadows()
        );
        let mutations = scene.render_mutations();
        assert_eq!(mutations.entries.len(), 1);
        assert!(
            mutations.entries[0]
                .flags
                .contains(SceneMutationFlags::RENDERABLE)
        );
    }
}
