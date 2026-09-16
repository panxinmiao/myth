use std::ops::Deref;
use std::sync::OnceLock;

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

    /// Morph Target original influences (use setter methods to modify)
    morph_target_influences: Vec<f32>,

    /// Optional legacy immediate-render history. The regular renderer keeps
    /// previous weights per view and never materializes this vector.
    prev_morph_target_influences: Vec<f32>,

    /// Author-data revision and target-set generation; neither is a render frame.
    morph_revision: u64,
    morph_generation: u64,

    /// Legacy immediate-render uniform, allocated only when explicitly used.
    /// Normal rendering packs a separate uniform owned by its render view.
    #[doc(hidden)]
    pub morph_uniforms: LazyMorphUniformBuffer,

    // pub(crate) morph_dirty: bool,
    pub(crate) morph_update_frames: u8,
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
            morph_target_influences: Vec::new(),
            prev_morph_target_influences: Vec::new(),
            morph_revision: 0,
            morph_generation: 0,
            morph_uniforms: LazyMorphUniformBuffer::default(),
            // morph_dirty: false,
            morph_update_frames: 0,
        }
    }

    /// Returns the morph target influences as a slice
    #[inline]
    pub fn morph_target_influences(&self) -> &[f32] {
        &self.morph_target_influences
    }

    /// Content revision for view-owned deformation history.
    #[doc(hidden)]
    #[must_use]
    pub fn morph_revision(&self) -> u64 {
        self.morph_revision
    }

    /// Changes when the target set is replaced, invalidating every view's history.
    #[doc(hidden)]
    #[must_use]
    pub fn morph_generation(&self) -> u64 {
        self.morph_generation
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
        self.morph_target_influences = vec![0.0; target_count as usize];
        // Legacy immediate-render history is materialized only by its explicit
        // compatibility API. Normal rendering owns this storage per view.
        self.prev_morph_target_influences.clear();
        self.morph_revision = self.morph_revision.wrapping_add(1);
        self.morph_generation = self.morph_generation.wrapping_add(1);

        // Re-initialization is a temporal reset: no packed state from a
        // previous geometry is allowed to survive into the new target set.
        self.morph_uniforms.reset(vertex_count);
        self.morph_update_frames = 0;
    }

    /// Calls this at the end of each frame to latch current morph target influences into the "previous" cache.
    pub fn latch_previous_morph_weights(&mut self) {
        self.prev_morph_target_influences
            .clone_from(&self.morph_target_influences);
    }

    /// set influence for a single morph target
    pub fn set_morph_target_influence(&mut self, index: usize, weight: f32) {
        if index < self.morph_target_influences.len()
            && self.morph_target_influences[index].to_bits() != weight.to_bits()
        {
            self.morph_target_influences[index] = weight;
            self.morph_revision = self.morph_revision.wrapping_add(1);
            self.morph_update_frames = 2;
        }
    }

    /// batch set morph target influences
    pub fn set_morph_target_influences(&mut self, weights: &[f32]) {
        let len = weights.len().min(self.morph_target_influences.len());
        if self.morph_target_influences[..len] != weights[..len] {
            self.morph_target_influences[..len].copy_from_slice(&weights[..len]);
            self.morph_revision = self.morph_revision.wrapping_add(1);
            // self.morph_dirty = true;
            // Once changed, we must update the GPU buffer for 2 consecutive frames!
            // Frame 1: Push the new current weights to GPU.
            // Frame 2: Push the latched prev_weights to GPU (to zero out velocity).
            self.morph_update_frames = 2;
        }
    }

    /// Packs current and previous morph weights into the GPU-facing uniform.
    ///
    /// This legacy single-consumer helper does not advance temporal history.
    /// Pair it with [`Self::commit_morph_history`] only after submission. The
    /// engine's regular renderer uses [`Self::pack_morph_uniforms`] with its own
    /// view history instead; using this API additionally allocates a legacy cache.
    pub fn prepare_morph_uniforms(&self) {
        if self.morph_target_influences.is_empty() || self.morph_update_frames == 0 {
            return;
        }
        let mut packed = self.morph_uniforms.write();
        self.pack_morph_uniforms(&self.prev_morph_target_influences, &mut packed);
    }

    /// Packs current author weights against an explicitly owned previous pose.
    ///
    /// This does not mutate the mesh or its legacy temporal cache. Renderers use
    /// it with the last successfully submitted weights of their own view.
    #[doc(hidden)]
    pub fn pack_morph_uniforms(&self, previous_weights: &[f32], packed: &mut MorphUniforms) {
        packed.vertex_count = self.morph_uniforms.vertex_count;

        let mut active_targets = ActiveMorphTargets::new();

        let active_memberships_match = collect_current_morph_targets(
            &self.morph_target_influences,
            previous_weights,
            &mut active_targets,
        );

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
        if self.morph_target_influences.is_empty() || self.morph_update_frames == 0 {
            return;
        }
        self.morph_update_frames -= 1;
        self.latch_previous_morph_weights();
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

    fn morph_mesh(target_count: u32) -> Mesh {
        let geometry = GeometryHandle::from(KeyData::from_ffi(0x0000_0001_0000_0001));
        let material = MaterialHandle::from(KeyData::from_ffi(0x0000_0001_0000_0002));
        let mut mesh = Mesh::new(geometry, material);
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
    fn initialized_morph_mesh_does_not_allocate_legacy_render_history() {
        let mesh = morph_mesh(256);
        assert!(!mesh.morph_uniforms.is_initialized());
        let mut packed = MorphUniforms::default();
        mesh.pack_morph_uniforms(mesh.morph_target_influences(), &mut packed);
        assert_eq!(packed.vertex_count, 17);
        assert!(!mesh.morph_uniforms.is_initialized());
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
        assert_eq!(mesh.morph_update_frames, 0);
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
