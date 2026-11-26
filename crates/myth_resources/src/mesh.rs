use std::ops::Deref;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

use smallvec::SmallVec;
use uuid::Uuid;

use crate::buffer::{BufferReadGuard, CpuBuffer};
use crate::uniforms::{MORPH_FLAG_CURRENT_PREVIOUS_INDICES_MATCH, MorphUniforms};
use crate::{GeometryHandle, MaterialHandle};

pub const MAX_MORPH_TARGETS: usize = 128;
pub const MORPH_WEIGHT_THRESHOLD: f32 = 0.0000;

type ActiveMorphTargets = SmallVec<[(u32, f32); MAX_MORPH_TARGETS]>;

fn compare_active_morph_targets(a: (u32, f32), b: (u32, f32)) -> std::cmp::Ordering {
    b.1.abs().total_cmp(&a.1.abs()).then_with(|| a.0.cmp(&b.0))
}

/// Lazily owns the relatively large GPU-facing morph uniform.
///
/// Most meshes are rigid and never need this buffer. Keeping the payload
/// behind a box avoids embedding the full [`MorphUniforms`] value in every
/// [`Mesh`], while [`Deref`] preserves the existing `CpuBuffer` call sites.
#[doc(hidden)]
#[derive(Debug, Default)]
pub struct LazyMorphUniformBuffer {
    buffer: OnceLock<Box<CpuBuffer<MorphUniforms>>>,
    vertex_count: u32,
}

impl LazyMorphUniformBuffer {
    #[inline]
    #[must_use]
    pub fn is_initialized(&self) -> bool {
        self.buffer.get().is_some()
    }

    #[inline]
    #[doc(hidden)]
    pub fn get_or_init(&self) -> &CpuBuffer<MorphUniforms> {
        self.buffer.get_or_init(|| {
            Box::new(CpuBuffer::new(
                MorphUniforms {
                    vertex_count: self.vertex_count,
                    ..MorphUniforms::default()
                },
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                None,
            ))
        })
    }

    fn reset(&mut self, vertex_count: u32) {
        self.vertex_count = vertex_count;
        if let Some(buffer) = self.buffer.get() {
            *buffer.write() = MorphUniforms {
                vertex_count,
                ..MorphUniforms::default()
            };
        }
    }
}

impl Clone for LazyMorphUniformBuffer {
    fn clone(&self) -> Self {
        let cloned = Self {
            vertex_count: self.vertex_count,
            ..Self::default()
        };
        if let Some(buffer) = self.buffer.get() {
            // Match CpuBuffer's clone contract: a cloned mesh gets a fresh
            // CPU buffer identity and no cached GPU handle.
            let _ = cloned.buffer.set(Box::new((**buffer).clone()));
        }
        cloned
    }
}

impl Deref for LazyMorphUniformBuffer {
    type Target = CpuBuffer<MorphUniforms>;

    #[inline]
    fn deref(&self) -> &Self::Target {
        self.get_or_init()
    }
}

fn collect_active_morph_targets(weights: &[f32], active: &mut ActiveMorphTargets) {
    active.clear();
    let mut already_sorted = true;
    let mut last_abs = f32::INFINITY;
    for (index, &weight) in weights.iter().enumerate() {
        let weight_abs = weight.abs();
        if weight_abs > MORPH_WEIGHT_THRESHOLD {
            if last_abs < weight_abs {
                already_sorted = false;
            }
            last_abs = weight_abs;
            // Mesh target vectors originate from a u32 target count.
            debug_assert!(u32::try_from(index).is_ok());
            active.push((index as u32, weight));
        }
    }

    // Match the old stable descending-by-absolute-weight order explicitly:
    // equal weights retain ascending source index without requiring a stable
    // sort scratch allocation.
    if !already_sorted {
        active.sort_unstable_by(|a, b| compare_active_morph_targets(*a, *b));
    }
    active.truncate(MAX_MORPH_TARGETS);
}

/// Collects the current set and detects whether the complete current and
/// previous active memberships match within the packed capacity.
///
/// The caller folds the remaining previous-order proof into the mandatory
/// uniform fill, avoiding a second steady-state traversal.
fn collect_current_morph_targets(
    current_weights: &[f32],
    previous_weights: &[f32],
    active: &mut ActiveMorphTargets,
) -> bool {
    if current_weights.len() != previous_weights.len() {
        collect_active_morph_targets(current_weights, active);
        return false;
    }

    active.clear();
    let mut memberships_match = true;
    let mut current_already_sorted = true;
    let mut last_current_abs = f32::INFINITY;

    for (index, (&current_weight, &previous_weight)) in
        current_weights.iter().zip(previous_weights).enumerate()
    {
        let current_abs = current_weight.abs();
        let previous_abs = previous_weight.abs();
        let current_is_active = current_abs > MORPH_WEIGHT_THRESHOLD;
        let previous_is_active = previous_abs > MORPH_WEIGHT_THRESHOLD;
        memberships_match &= current_is_active == previous_is_active;

        if current_is_active {
            if last_current_abs < current_abs {
                current_already_sorted = false;
            }
            last_current_abs = current_abs;
            // Mesh target vectors originate from a u32 target count.
            debug_assert!(u32::try_from(index).is_ok());
            active.push((index as u32, current_weight));
        }
    }

    if !current_already_sorted {
        active.sort_unstable_by(|a, b| compare_active_morph_targets(*a, *b));
    }
    memberships_match &= active.len() <= MAX_MORPH_TARGETS;
    active.truncate(MAX_MORPH_TARGETS);
    memberships_match
}

/// Morph version metadata and the optional legacy immediate-render history.
/// Rigid meshes never allocate this state. Current weights remain directly
/// accessible on Mesh, while render-view history remains external.
#[derive(Debug, Clone, Default)]
struct MorphState {
    writer: MorphWriterId,
    weights: Arc<[f32]>,
    previous_influences: Vec<f32>,
    revision: u64,
    generation: u64,
    update_frames: u8,
}

/// Cloned meshes can independently produce the same numerical revision.
#[derive(Debug)]
struct MorphWriterId(Arc<u64>);

impl Default for MorphWriterId {
    fn default() -> Self {
        static NEXT_ID: AtomicU64 = AtomicU64::new(1);
        Self(Arc::new(NEXT_ID.fetch_add(1, Ordering::Relaxed)))
    }
}

impl Clone for MorphWriterId {
    fn clone(&self) -> Self {
        Self::default()
    }
}

#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone)]
pub struct Mesh {
    uuid: Uuid,
    pub name: String,

    // === Rescources ===
    pub geometry: GeometryHandle,
    pub material: MaterialHandle,

    // === Instance-specific rendering settings ===
    pub visible: bool,

    pub cast_shadows: bool,
    pub receive_shadows: bool,

    // Render Order
    pub render_order: i32,

    /// Present only after explicit Morph initialization, including an empty
    /// target set whose generation and vertex count still need to be retained.
    morph: Option<Box<MorphState>>,

    /// Legacy immediate-render uniform, allocated only when explicitly used.
    /// Normal rendering packs a separate uniform owned by its render view.
    #[doc(hidden)]
    pub morph_uniforms: LazyMorphUniformBuffer,
}

impl Mesh {
    /// Returns the unique identifier for this mesh.
    #[inline]
    #[must_use]
    pub fn uuid(&self) -> Uuid {
        self.uuid
    }

    #[must_use]
    pub fn new(geometry: GeometryHandle, material: MaterialHandle) -> Self {
        let uuid = Uuid::new_v4();
        Self {
            uuid,
            name: format!("Mesh_{uuid}"),
            geometry,
            material,
            visible: true,
            cast_shadows: true,
            receive_shadows: true,
            render_order: 0,
            morph: None,
            morph_uniforms: LazyMorphUniformBuffer::default(),
        }
    }

    /// Returns the morph target influences as a slice
    #[inline]
    pub fn morph_target_influences(&self) -> &[f32] {
        self.morph.as_ref().map_or(&[], |morph| &*morph.weights)
    }

    /// Shares the exact authored weights with a renderer until its view is consumed.
    #[doc(hidden)]
    pub fn share_morph_target_influences(&self) -> Option<Arc<[f32]>> {
        self.morph.as_ref().map(|morph| Arc::clone(&morph.weights))
    }

    /// Vertex stride used to address each target's displacement data.
    #[doc(hidden)]
    pub fn morph_vertex_count(&self) -> u32 {
        self.morph_uniforms.vertex_count
    }

    /// Content revision for view-owned deformation history.
    #[doc(hidden)]
    #[must_use]
    pub fn morph_revision(&self) -> u64 {
        self.morph.as_ref().map_or(0, |morph| morph.revision)
    }

    /// Identity and lifetime of this mesh's weight writer across revisions.
    #[doc(hidden)]
    pub fn morph_weight_writer(&self) -> Option<&Arc<u64>> {
        self.morph.as_ref().map(|morph| &morph.writer.0)
    }

    /// Changes when the target set is replaced, invalidating every view's history.
    #[doc(hidden)]
    #[must_use]
    pub fn morph_generation(&self) -> u64 {
        self.morph.as_ref().map_or(0, |morph| morph.generation)
    }

    pub fn morph_uniforms(&self) -> BufferReadGuard<'_, MorphUniforms> {
        self.morph_uniforms.read()
    }

    pub fn morph_uniforms_mut(&mut self) -> crate::buffer::BufferGuard<'_, MorphUniforms> {
        self.morph_uniforms.write()
    }

    /// initialize morph target influences
    /// should be called after loading geometry
    pub fn init_morph_targets(&mut self, target_count: u32, vertex_count: u32) {
        let morph = self.morph.get_or_insert_with(Box::default);
        morph.weights = std::iter::repeat_n(0.0, target_count as usize).collect();
        // Legacy immediate-render history is materialized only by its explicit
        // compatibility API. Normal rendering owns this storage per view.
        morph.previous_influences.clear();
        morph.revision = morph.revision.wrapping_add(1);
        morph.generation = morph.generation.wrapping_add(1);
        morph.update_frames = 0;

        // Re-initialization is a temporal reset: no packed state from a
        // previous geometry is allowed to survive into the new target set.
        self.morph_uniforms.reset(vertex_count);
    }

    /// Calls this at the end of each frame to latch current morph target influences into the "previous" cache.
    pub fn latch_previous_morph_weights(&mut self) {
        if let Some(morph) = self.morph.as_mut() {
            morph.previous_influences.clear();
            morph.previous_influences.extend_from_slice(&morph.weights);
        }
    }

    /// set influence for a single morph target
    pub fn set_morph_target_influence(&mut self, index: usize, weight: f32) {
        let Some(morph) = self.morph.as_mut() else {
            return;
        };
        if index < morph.weights.len() && morph.weights[index].to_bits() != weight.to_bits() {
            Arc::make_mut(&mut morph.weights)[index] = weight;
            morph.revision = morph.revision.wrapping_add(1);
            morph.update_frames = 2;
        }
    }

    /// batch set morph target influences
    pub fn set_morph_target_influences(&mut self, weights: &[f32]) {
        let Some(morph) = self.morph.as_mut() else {
            return;
        };
        let len = weights.len().min(morph.weights.len());
        if morph.weights[..len] != weights[..len] {
            Arc::make_mut(&mut morph.weights)[..len].copy_from_slice(&weights[..len]);
            morph.revision = morph.revision.wrapping_add(1);
            // Once changed, we must update the GPU buffer for 2 consecutive frames!
            // Frame 1: Push the new current weights to GPU.
            // Frame 2: Push the latched prev_weights to GPU (to zero out velocity).
            morph.update_frames = 2;
        }
    }

    /// Packs current and previous morph weights into the GPU-facing uniform.
    ///
    /// This legacy single-consumer helper does not advance temporal history.
    /// Pair it with [`Self::commit_morph_history`] only after submission. The
    /// engine's regular renderer uses [`Self::pack_morph_uniforms`] with its own
    /// view history instead; using this API additionally allocates a legacy cache.
    pub fn prepare_morph_uniforms(&self) {
        let Some(morph) = self.morph.as_ref() else {
            return;
        };
        if morph.weights.is_empty() || morph.update_frames == 0 {
            return;
        }
        let mut packed = self.morph_uniforms.write();
        self.pack_morph_uniforms(&morph.previous_influences, &mut packed);
    }

    /// Packs current author weights against an explicitly owned previous pose.
    ///
    /// This does not mutate the mesh or its legacy temporal cache. Renderers use
    /// it with the last successfully submitted weights of their own view.
    #[doc(hidden)]
    pub fn pack_morph_uniforms(&self, previous_weights: &[f32], packed: &mut MorphUniforms) {
        Self::pack_morph_weights(
            self.morph_vertex_count(),
            self.morph_target_influences(),
            previous_weights,
            packed,
        );
    }

    /// Packs one published pose against the previous weights of a particular view.
    #[doc(hidden)]
    pub fn pack_morph_weights(
        vertex_count: u32,
        current_weights: &[f32],
        previous_weights: &[f32],
        packed: &mut MorphUniforms,
    ) {
        packed.vertex_count = vertex_count;

        let mut active_targets = ActiveMorphTargets::new();

        let active_memberships_match =
            collect_current_morph_targets(current_weights, previous_weights, &mut active_targets);

        packed.count = active_targets.len() as u32;
        packed.flags = 0;
        let mut indices_match = active_memberships_match;
        let mut last_previous_abs = f32::INFINITY;
        let mut last_previous_index = 0;
        for (packed_index, &(target_index, weight)) in active_targets.iter().enumerate() {
            let vec_index = packed_index / 4;
            let component = packed_index % 4;
            packed.weights[vec_index][component] = weight;
            packed.indices[vec_index][component] = target_index;

            if indices_match {
                // This value is needed by the shared-index velocity path
                // anyway. Prove canonical previous ordering while it is hot,
                // so the common steady case needs no additional traversal.
                let previous_weight = previous_weights[target_index as usize];
                packed.prev_weights[vec_index][component] = previous_weight;
                let previous_abs = previous_weight.abs();
                indices_match = last_previous_abs > previous_abs
                    || (last_previous_abs.to_bits() == previous_abs.to_bits()
                        && last_previous_index <= target_index);
                last_previous_abs = previous_abs;
                last_previous_index = target_index;
            }
        }

        if indices_match {
            packed.prev_count = active_targets.len() as u32;
            packed.flags |= MORPH_FLAG_CURRENT_PREVIOUS_INDICES_MATCH;
        } else {
            // Active-set transitions require an independent previous top-128
            // selection. Reuse the same inline scratch; if more than 128
            // targets are active, SmallVec spills at most once.
            collect_active_morph_targets(previous_weights, &mut active_targets);
            packed.prev_count = active_targets.len() as u32;
            let mut indices_match = packed.count == packed.prev_count;
            for (packed_index, &(target_index, weight)) in active_targets.iter().enumerate() {
                let vec_index = packed_index / 4;
                let component = packed_index % 4;
                packed.prev_weights[vec_index][component] = weight;
                packed.prev_indices[vec_index][component] = target_index;
                indices_match &= packed.indices[vec_index][component] == target_index;
            }
            if indices_match {
                packed.flags |= MORPH_FLAG_CURRENT_PREVIOUS_INDICES_MATCH;
            }
        }
        // Packed slots beyond count/prev_count are deliberately left alone.
        // No shader may read them, and avoiding a 2 KiB clear/copy is material
        // on the per-frame animated-morph CPU path.
    }

    /// Commits one successfully submitted morph-history step.
    pub fn commit_morph_history(&mut self) {
        let Some(morph) = self.morph.as_mut() else {
            return;
        };
        if morph.weights.is_empty() || morph.update_frames == 0 {
            return;
        }
        morph.update_frames -= 1;
        morph.previous_influences.clear();
        morph.previous_influences.extend_from_slice(&morph.weights);
    }

    /// Packs and immediately commits morph history.
    ///
    /// This compatibility helper is appropriate only when the caller knows
    /// the prepared data will be consumed. Render backends should use the
    /// split prepare/commit methods so an abandoned frame does not advance
    /// temporal state.
    pub fn update_morph_uniforms(&mut self) {
        self.prepare_morph_uniforms();
        self.commit_morph_history();
    }
}

#[cfg(test)]
#[allow(clippy::float_cmp)]
mod tests {
    use slotmap::KeyData;

    use super::*;

    fn rigid_mesh() -> Mesh {
        let geometry = GeometryHandle::from(KeyData::from_ffi(0x0000_0001_0000_0001));
        let material = MaterialHandle::from(KeyData::from_ffi(0x0000_0001_0000_0002));
        Mesh::new(geometry, material)
    }

    fn morph_mesh(target_count: u32) -> Mesh {
        let mut mesh = rigid_mesh();
        mesh.init_morph_targets(target_count, 17);
        mesh
    }

    fn packed_weight(array: &crate::uniforms::UniformArray<glam::Vec4, 32>, index: usize) -> f32 {
        array[index / 4][index % 4]
    }

    fn packed_index(array: &crate::uniforms::UniformArray<glam::UVec4, 32>, index: usize) -> u32 {
        array[index / 4][index % 4]
    }

    fn reference_targets(weights: &[f32]) -> Vec<(u32, f32)> {
        let mut targets = weights
            .iter()
            .copied()
            .enumerate()
            .filter(|(_, weight)| weight.abs() > MORPH_WEIGHT_THRESHOLD)
            .map(|(index, weight)| (index as u32, weight))
            .collect::<Vec<_>>();
        targets.sort_by(|a, b| b.1.abs().total_cmp(&a.1.abs()).then_with(|| a.0.cmp(&b.0)));
        targets.truncate(MAX_MORPH_TARGETS);
        targets
    }

    #[test]
    fn packed_targets_match_an_independent_reference_across_boundary_values() {
        let mut cases = vec![
            (Vec::new(), Vec::new()),
            (
                vec![
                    f32::NAN,
                    0.0,
                    -0.0,
                    f32::INFINITY,
                    f32::NEG_INFINITY,
                    1.0,
                    -1.0,
                    2.0,
                    -2.0,
                ],
                vec![
                    3.0,
                    f32::NAN,
                    0.0,
                    f32::NEG_INFINITY,
                    f32::INFINITY,
                    -1.0,
                    1.0,
                    -2.0,
                    2.0,
                ],
            ),
            (
                vec![f32::INFINITY, f32::NEG_INFINITY, 2.0, -2.0],
                vec![f32::INFINITY, f32::NEG_INFINITY, 1.0, -1.0],
            ),
            (vec![1.0, -1.0, 2.0, -2.0], vec![0.5, -0.5, 1.0, -1.0]),
            (vec![1.0, 1.0], vec![1.0, 2.0]),
        ];
        for target_count in [127_usize, 128, 129, 256] {
            let previous = (0..target_count)
                .map(|index| ((index * 5) % 17) as f32 - 8.0)
                .collect::<Vec<_>>();
            let current = (0..target_count)
                .map(|index| {
                    let weight = ((target_count - index) % 19) as f32 - 9.0;
                    if index % 31 == 0 { f32::NAN } else { weight }
                })
                .collect::<Vec<_>>();
            cases.push((previous, current));
        }

        for (case_index, (previous, current)) in cases.into_iter().enumerate() {
            assert_eq!(previous.len(), current.len());
            let mut mesh = morph_mesh(previous.len() as u32);
            if previous.is_empty() {
                let uniforms = mesh.morph_uniforms();
                assert_eq!(uniforms.count, 0, "case {case_index}");
                assert_eq!(uniforms.prev_count, 0, "case {case_index}");
                continue;
            }

            mesh.set_morph_target_influences(&previous);
            mesh.update_morph_uniforms();
            mesh.set_morph_target_influences(&current);
            mesh.prepare_morph_uniforms();

            let expected_current = reference_targets(&current);
            let expected_previous = reference_targets(&previous);
            let expected_match = expected_current
                .iter()
                .map(|(index, _)| index)
                .eq(expected_previous.iter().map(|(index, _)| index));
            let uniforms = mesh.morph_uniforms();
            assert_eq!(
                uniforms.count as usize,
                expected_current.len(),
                "case {case_index}"
            );
            assert_eq!(
                uniforms.prev_count as usize,
                expected_previous.len(),
                "case {case_index}"
            );
            assert_eq!(
                uniforms.flags & MORPH_FLAG_CURRENT_PREVIOUS_INDICES_MATCH != 0,
                expected_match,
                "case {case_index}"
            );

            for (packed, &(expected_index, expected_weight)) in expected_current.iter().enumerate()
            {
                assert_eq!(
                    packed_index(&uniforms.indices, packed),
                    expected_index,
                    "current index in case {case_index}, slot {packed}"
                );
                assert_eq!(
                    packed_weight(&uniforms.weights, packed).to_bits(),
                    expected_weight.to_bits(),
                    "current weight in case {case_index}, slot {packed}"
                );
            }
            for (packed, &(expected_index, expected_weight)) in expected_previous.iter().enumerate()
            {
                let actual_index = if expected_match {
                    packed_index(&uniforms.indices, packed)
                } else {
                    packed_index(&uniforms.prev_indices, packed)
                };
                assert_eq!(
                    actual_index, expected_index,
                    "previous index in case {case_index}, slot {packed}"
                );
                assert_eq!(
                    packed_weight(&uniforms.prev_weights, packed).to_bits(),
                    expected_weight.to_bits(),
                    "previous weight in case {case_index}, slot {packed}"
                );
            }
        }
    }

    #[test]
    fn previous_only_target_survives_weight_to_zero() {
        let mut mesh = morph_mesh(1);
        mesh.set_morph_target_influences(&[1.0]);
        mesh.update_morph_uniforms();

        mesh.set_morph_target_influences(&[0.0]);
        mesh.prepare_morph_uniforms();

        let uniforms = mesh.morph_uniforms();
        assert_eq!(uniforms.count, 0);
        assert_eq!(uniforms.prev_count, 1);
        assert_eq!(packed_index(&uniforms.prev_indices, 0), 0);
        assert_eq!(packed_weight(&uniforms.prev_weights, 0), 1.0);
        assert_eq!(
            uniforms.flags & MORPH_FLAG_CURRENT_PREVIOUS_INDICES_MATCH,
            0
        );
    }

    #[test]
    fn disjoint_current_and_previous_targets_keep_independent_indices() {
        let mut mesh = morph_mesh(2);
        mesh.set_morph_target_influences(&[1.0, 0.0]);
        mesh.update_morph_uniforms();

        mesh.set_morph_target_influences(&[0.0, 0.5]);
        mesh.prepare_morph_uniforms();

        let uniforms = mesh.morph_uniforms();
        assert_eq!(uniforms.count, 1);
        assert_eq!(uniforms.prev_count, 1);
        assert_eq!(packed_index(&uniforms.indices, 0), 1);
        assert_eq!(packed_weight(&uniforms.weights, 0), 0.5);
        assert_eq!(packed_index(&uniforms.prev_indices, 0), 0);
        assert_eq!(packed_weight(&uniforms.prev_weights, 0), 1.0);
        assert_eq!(
            uniforms.flags & MORPH_FLAG_CURRENT_PREVIOUS_INDICES_MATCH,
            0
        );
    }

    #[test]
    fn current_and_previous_each_select_their_own_top_128_targets() {
        let mut mesh = morph_mesh(256);
        let previous = (0..256).map(|index| (index + 1) as f32).collect::<Vec<_>>();
        mesh.set_morph_target_influences(&previous);
        mesh.update_morph_uniforms();

        let current = (0..256)
            .map(|index| (256 - index) as f32)
            .collect::<Vec<_>>();
        mesh.set_morph_target_influences(&current);
        mesh.prepare_morph_uniforms();

        let uniforms = mesh.morph_uniforms();
        assert_eq!(uniforms.count, MAX_MORPH_TARGETS as u32);
        assert_eq!(uniforms.prev_count, MAX_MORPH_TARGETS as u32);
        for packed in 0..MAX_MORPH_TARGETS {
            assert_eq!(packed_index(&uniforms.indices, packed), packed as u32);
            assert_eq!(
                packed_index(&uniforms.prev_indices, packed),
                (255 - packed) as u32
            );
        }
        assert_eq!(packed_weight(&uniforms.weights, 127), 129.0);
        assert_eq!(packed_weight(&uniforms.prev_weights, 127), 129.0);
        assert_eq!(
            uniforms.flags & MORPH_FLAG_CURRENT_PREVIOUS_INDICES_MATCH,
            0
        );
    }

    #[test]
    fn matching_index_sets_enable_the_steady_velocity_fast_path() {
        let mut mesh = morph_mesh(3);
        mesh.set_morph_target_influences(&[3.0, 2.0, 0.0]);
        mesh.update_morph_uniforms();

        mesh.set_morph_target_influences(&[1.5, 1.0, 0.0]);
        mesh.prepare_morph_uniforms();

        let uniforms = mesh.morph_uniforms();
        assert_eq!(uniforms.count, 2);
        assert_eq!(uniforms.prev_count, 2);
        assert_ne!(
            uniforms.flags & MORPH_FLAG_CURRENT_PREVIOUS_INDICES_MATCH,
            0
        );
        for packed in 0..2 {
            assert_eq!(packed_index(&uniforms.indices, packed), packed as u32);
        }
        assert_eq!(packed_weight(&uniforms.weights, 0), 1.5);
        assert_eq!(packed_weight(&uniforms.weights, 1), 1.0);
        assert_eq!(packed_weight(&uniforms.prev_weights, 0), 3.0);
        assert_eq!(packed_weight(&uniforms.prev_weights, 1), 2.0);
    }

    #[test]
    fn matching_top_128_sets_enable_the_fast_path_after_scratch_spill() {
        let mut mesh = morph_mesh(256);
        let previous = (0..256).map(|index| (index + 1) as f32).collect::<Vec<_>>();
        mesh.set_morph_target_influences(&previous);
        mesh.update_morph_uniforms();

        let current = previous
            .iter()
            .map(|weight| weight * 0.5)
            .collect::<Vec<_>>();
        mesh.set_morph_target_influences(&current);
        mesh.prepare_morph_uniforms();

        let uniforms = mesh.morph_uniforms();
        assert_eq!(uniforms.count, MAX_MORPH_TARGETS as u32);
        assert_eq!(uniforms.prev_count, MAX_MORPH_TARGETS as u32);
        assert_ne!(
            uniforms.flags & MORPH_FLAG_CURRENT_PREVIOUS_INDICES_MATCH,
            0
        );
        for packed in 0..MAX_MORPH_TARGETS {
            assert_eq!(
                packed_index(&uniforms.indices, packed),
                packed_index(&uniforms.prev_indices, packed)
            );
        }
    }

    #[test]
    fn reordered_index_sets_disable_the_steady_velocity_fast_path() {
        let mut mesh = morph_mesh(2);
        mesh.set_morph_target_influences(&[2.0, 1.0]);
        mesh.update_morph_uniforms();

        mesh.set_morph_target_influences(&[1.0, 2.0]);
        mesh.prepare_morph_uniforms();

        let uniforms = mesh.morph_uniforms();
        assert_eq!(uniforms.count, 2);
        assert_eq!(uniforms.prev_count, 2);
        assert_eq!(packed_index(&uniforms.indices, 0), 1);
        assert_eq!(packed_index(&uniforms.prev_indices, 0), 0);
        assert_eq!(
            uniforms.flags & MORPH_FLAG_CURRENT_PREVIOUS_INDICES_MATCH,
            0
        );
    }

    #[test]
    fn rigid_mesh_does_not_embed_or_initialize_the_morph_uniform() {
        let mut mesh = rigid_mesh();

        mesh.set_morph_target_influence(0, 1.0);
        mesh.set_morph_target_influences(&[1.0]);
        mesh.latch_previous_morph_weights();
        mesh.prepare_morph_uniforms();
        mesh.commit_morph_history();
        let mut packed = MorphUniforms::default();
        mesh.pack_morph_uniforms(&[], &mut packed);

        assert!(mesh.morph.is_none());
        assert_eq!(mesh.morph_revision(), 0);
        assert_eq!(mesh.morph_generation(), 0);
        assert!(mesh.morph_target_influences().is_empty());
        assert!(!mesh.morph_uniforms.is_initialized());
        assert_eq!(packed.count, 0);
        assert_eq!(packed.prev_count, 0);
    }

    #[test]
    fn initialized_morph_mesh_does_not_allocate_legacy_render_history() {
        let mesh = morph_mesh(256);
        assert!(!mesh.morph_uniforms.is_initialized());
        let mut packed = MorphUniforms::default();
        mesh.pack_morph_uniforms(mesh.morph_target_influences(), &mut packed);
        assert_eq!(packed.vertex_count, 17);
        assert!(!mesh.morph_uniforms.is_initialized());
    }

    #[test]
    fn empty_morph_reinitialization_preserves_reset_identity_without_legacy_materialization() {
        let mut mesh = rigid_mesh();
        mesh.init_morph_targets(0, 19);
        assert_eq!((mesh.morph_revision(), mesh.morph_generation()), (1, 1));
        mesh.set_morph_target_influence(0, 1.0);
        mesh.set_morph_target_influences(&[1.0]);
        assert_eq!(mesh.morph_revision(), 1);

        mesh.init_morph_targets(2, 23);
        assert_eq!((mesh.morph_revision(), mesh.morph_generation()), (2, 2));
        mesh.set_morph_target_influence(1, 0.75);
        let changed_revision = mesh.morph_revision();
        mesh.set_morph_target_influence(1, 0.75);
        mesh.set_morph_target_influence(2, 1.0);
        mesh.set_morph_target_influences(&[0.0, 0.75]);
        assert_eq!(mesh.morph_revision(), changed_revision);
        mesh.commit_morph_history();
        assert_eq!(
            mesh.morph.as_ref().unwrap().previous_influences,
            [0.0, 0.75]
        );

        mesh.init_morph_targets(0, 29);
        assert_eq!(mesh.morph_revision(), changed_revision.wrapping_add(1));
        assert_eq!(mesh.morph_generation(), 3);
        assert!(mesh.morph.as_ref().unwrap().previous_influences.is_empty());
        assert_eq!(mesh.morph.as_ref().unwrap().update_frames, 0);
        let mut packed = MorphUniforms::default();
        mesh.pack_morph_uniforms(&[], &mut packed);
        assert_eq!(packed.vertex_count, 29);
        assert_eq!(packed.count, 0);
        assert_eq!(packed.prev_count, 0);
        assert!(!mesh.morph_uniforms.is_initialized());

        mesh.init_morph_targets(1, 31);
        assert_eq!(mesh.morph_generation(), 4);
        assert_eq!(mesh.morph_target_influences(), [0.0]);
        assert!(!mesh.morph_uniforms.is_initialized());
    }

    #[test]
    fn morph_state_clone_is_independent_and_keeps_legacy_uniform_lazy() {
        let mut source = morph_mesh(2);
        source.set_morph_target_influences(&[0.25, 0.75]);
        source.commit_morph_history();
        let mut cloned = source.clone();
        assert_eq!(cloned.morph_revision(), source.morph_revision());
        assert_eq!(cloned.morph_generation(), source.morph_generation());
        assert!(!cloned.morph_uniforms.is_initialized());
        cloned.set_morph_target_influence(1, 0.5);
        cloned.commit_morph_history();
        assert_eq!(source.morph_target_influences(), [0.25, 0.75]);
        assert_eq!(
            source.morph.as_ref().unwrap().previous_influences,
            [0.25, 0.75]
        );
        assert_eq!(
            cloned.morph.as_ref().unwrap().previous_influences,
            [0.25, 0.5]
        );
        assert_eq!(
            source.morph_revision().wrapping_add(1),
            cloned.morph_revision()
        );
        assert!(!source.morph_uniforms.is_initialized());
        assert!(!cloned.morph_uniforms.is_initialized());
    }

    #[test]
    fn legacy_buffer_materialized_before_morph_initialization_is_reset_in_place() {
        let mut mesh = rigid_mesh();
        let uniform_id = mesh.morph_uniforms.id();
        assert!(mesh.morph.is_none());
        mesh.morph_uniforms_mut().count = 9;
        mesh.init_morph_targets(1, 37);
        assert_eq!(mesh.morph_uniforms.id(), uniform_id);
        assert_eq!(mesh.morph_uniforms().vertex_count, 37);
        assert_eq!(mesh.morph_uniforms().count, 0);
        mesh.set_morph_target_influence(0, 0.5);
        mesh.prepare_morph_uniforms();
        assert_eq!(mesh.morph_uniforms().weights[0].x, 0.5);
    }

    #[test]
    fn lazy_morph_uniform_clone_preserves_cpu_buffer_contract() {
        let geometry = GeometryHandle::from(KeyData::from_ffi(0x0000_0001_0000_0001));
        let material = MaterialHandle::from(KeyData::from_ffi(0x0000_0001_0000_0002));
        let rigid = Mesh::new(geometry, material);
        let rigid_clone = rigid.clone();
        assert!(!rigid.morph_uniforms.is_initialized());
        assert!(!rigid_clone.morph_uniforms.is_initialized());

        let mut morph = morph_mesh(1);
        morph.set_morph_target_influence(0, 0.75);
        morph.prepare_morph_uniforms();
        let source_id = morph.morph_uniforms.id();
        let cloned = morph.clone();
        assert!(cloned.morph_uniforms.is_initialized());
        assert_ne!(cloned.morph_uniforms.id(), source_id);
        let cloned_uniforms = cloned.morph_uniforms();
        assert_eq!(cloned_uniforms.vertex_count, 17);
        assert_eq!(cloned_uniforms.count, 1);
        assert_eq!(cloned_uniforms.weights[0].x, 0.75);
        assert_eq!(cloned_uniforms.indices[0].x, 0);
        drop(cloned_uniforms);
        assert!(cloned.morph_uniforms.gpu_handle().is_none());
    }

    #[test]
    fn reinitializing_morph_targets_clears_temporal_uniform_state() {
        let mut mesh = morph_mesh(2);
        mesh.set_morph_target_influences(&[1.0, 0.0]);
        mesh.update_morph_uniforms();
        mesh.set_morph_target_influences(&[0.0, 0.5]);
        mesh.prepare_morph_uniforms();
        assert_eq!(mesh.morph_uniforms().prev_count, 1);

        mesh.init_morph_targets(1, 23);

        assert_eq!(mesh.morph_target_influences(), &[0.0]);
        assert_eq!(mesh.morph.as_ref().unwrap().update_frames, 0);
        let uniforms = mesh.morph_uniforms();
        assert_eq!(uniforms.vertex_count, 23);
        assert_eq!(uniforms.count, 0);
        assert_eq!(uniforms.prev_count, 0);
        assert_eq!(uniforms.flags, 0);
        for packed in 0..MAX_MORPH_TARGETS {
            assert_eq!(packed_weight(&uniforms.weights, packed), 0.0);
            assert_eq!(packed_weight(&uniforms.prev_weights, packed), 0.0);
            assert_eq!(packed_index(&uniforms.indices, packed), 0);
            assert_eq!(packed_index(&uniforms.prev_indices, packed), 0);
        }
    }
}
