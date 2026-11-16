//! Unified Draw Command Submission
//!
//! Provides [`submit_scene_submission`], the single function responsible for
//! translating a backend-neutral scene submission into GPU render-pass calls. All
//! scene-drawing passes invoke this function, ensuring consistent state
//! management and eliminating duplicated draw-loop boilerplate.
//!
//! [`DrawCommand`] stores compact slots into a graph-attempt-owned resource
//! table. Stable physical IDs carried by that table provide identity without
//! depending on WGPU wrapper addresses.

use crate::core::binding::PreparedBindGroupId;
#[cfg(feature = "rdg_bench_support")]
use crate::graph::core::RdgMeshSubmissionSnapshot;
use crate::graph::core::scene_submission::{
    GpuIndexedIndirectBatch, GpuIndexedIndirectStream, ResolvedSceneSubmission,
    SceneSubmissionPlanId, SceneSubmissionResolver,
};
use crate::graph::frame::{
    DrawBindGroupSlot, DrawBufferSlot, DrawCommand, DrawVertexBufferBinding,
};
use crate::pipeline::{PipelineCache, RenderPipelineId};

/// Submit a pre-baked draw plan through a raw render pass.
///
/// The pipeline cache is append-only for the lifetime of a graph attempt.
/// Its deprecated `clear()` API must not run between stream finalization and
/// execute; the composer's immutable cache borrow enforces that contract on
/// the current serial path. Pipelines are resolved only when their stable ID
/// changes.
///
/// # Bind Group Convention
///
/// * **Group 0** (frame / camera / lights) — set by the caller.
/// * **Group 1** (material) — selected by the draw command.
/// * **Group 2** (object / transform) — CPU-direct commands select a dynamic
///   offset; GPU-indirect batches select one prepared, immutable scene binding.
/// * **Group 3** (screen / transient + clustered lighting) — set by the
///   caller at pass level.
pub(crate) fn submit_scene_submission<'pass>(
    pass: &mut wgpu::RenderPass<'pass>,
    submissions: SceneSubmissionResolver<'pass>,
    plan: SceneSubmissionPlanId,
    pipeline_cache: &'pass PipelineCache,
) {
    submit_scene_submission_impl::<0>(pass, submissions, plan, pipeline_cache);
}

pub(crate) fn submit_opaque_scene_submission<'pass>(
    pass: &mut wgpu::RenderPass<'pass>,
    submissions: SceneSubmissionResolver<'pass>,
    plan: SceneSubmissionPlanId,
    pipeline_cache: &'pass PipelineCache,
) {
    if submissions.has_opaque_replacements() {
        submit_scene_submission_impl::<1>(pass, submissions, plan, pipeline_cache);
    } else {
        submit_scene_submission_impl::<0>(pass, submissions, plan, pipeline_cache);
    }
}

pub(crate) fn submit_native_depth_submission<'pass>(
    pass: &mut wgpu::RenderPass<'pass>,
    submissions: SceneSubmissionResolver<'pass>,
    plan: SceneSubmissionPlanId,
    pipeline_cache: &'pass PipelineCache,
) {
    if submissions.has_deferred_opaque_depth() {
        submit_scene_submission_impl::<2>(pass, submissions, plan, pipeline_cache);
    } else {
        submit_scene_submission_impl::<0>(pass, submissions, plan, pipeline_cache);
    }
}

pub(crate) fn submit_fallback_depth_submission<'pass>(
    pass: &mut wgpu::RenderPass<'pass>,
    submissions: SceneSubmissionResolver<'pass>,
    plan: SceneSubmissionPlanId,
    pipeline_cache: &'pass PipelineCache,
) {
    // Only exact CPU-direct members were admitted for deferred depth ownership.
    let commands = match submissions.resolve(plan) {
        ResolvedSceneSubmission::CpuDirect(commands) => commands,
        ResolvedSceneSubmission::Hybrid { cpu_direct, .. } => cpu_direct,
        ResolvedSceneSubmission::GpuIndexedIndirect(_) => return,
    };
    submit_cpu_direct::<3>(pass, submissions, commands, pipeline_cache);
}

fn submit_scene_submission_impl<'pass, const FILTER: u8>(
    pass: &mut wgpu::RenderPass<'pass>,
    submissions: SceneSubmissionResolver<'pass>,
    plan: SceneSubmissionPlanId,
    pipeline_cache: &'pass PipelineCache,
) {
    match submissions.resolve(plan) {
        ResolvedSceneSubmission::CpuDirect(commands) => {
            submit_cpu_direct::<FILTER>(pass, submissions, commands, pipeline_cache);
        }
        ResolvedSceneSubmission::GpuIndexedIndirect(stream) => {
            submit_gpu_indexed_indirect(pass, submissions, stream, pipeline_cache);
        }
        ResolvedSceneSubmission::Hybrid {
            cpu_direct,
            gpu_indirect,
        } => {
            // The ownership mask established before graph construction proves
            // these cohorts are disjoint. Keeping both calls in the same
            // render pass avoids a second attachment transition while each
            // backend retains its specialized, branch-free inner loop.
            submit_gpu_indexed_indirect(pass, submissions, gpu_indirect, pipeline_cache);
            // Submit Direct second so its existing state tracker observes a
            // clean local baseline and overwrites every dynamic state it may
            // use (including stencil reference). The current GPU Scene tier
            // owns no dynamic stencil state, matching a pure-GPU pass start.
            submit_cpu_direct::<FILTER>(pass, submissions, cpu_direct, pipeline_cache);
        }
    }
}

/// Submit a contiguous portion of the already-finalized transparent queue.
/// The cutoff is a sort-key boundary; no material or scene lookup occurs here.
pub(crate) fn submit_scene_submission_range<'pass>(
    pass: &mut wgpu::RenderPass<'pass>,
    submissions: SceneSubmissionResolver<'pass>,
    plan: SceneSubmissionPlanId,
    pipeline_cache: &'pass PipelineCache,
    sort_range: std::ops::Range<u64>,
) {
    match submissions.resolve(plan) {
        ResolvedSceneSubmission::CpuDirect(commands) => {
            if submissions.has_custom_order(plan) {
                // Composite application order need not be monotonic in depth.
                // Submit maximal in-range runs in their final order. Each draw
                // belongs to exactly one half-open segment, even after reordering.
                let mut index = 0;
                while index < commands.len() {
                    while index < commands.len() && !sort_range.contains(&commands[index].sort_key)
                    {
                        index += 1;
                    }
                    let start = index;
                    while index < commands.len() && sort_range.contains(&commands[index].sort_key) {
                        index += 1;
                    }
                    if start < index {
                        submit_cpu_direct::<0>(
                            pass,
                            submissions,
                            &commands[start..index],
                            pipeline_cache,
                        );
                    }
                }
                return;
            }
            let start = commands.partition_point(|c| c.sort_key < sort_range.start);
            let end = commands.partition_point(|c| c.sort_key < sort_range.end);
            submit_cpu_direct::<0>(pass, submissions, &commands[start..end], pipeline_cache);
        }
        _ => panic!("transparent sort-depth segments require the CPU-direct sorted queue"),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[allow(
    clippy::struct_excessive_bools,
    reason = "each bit directly gates one independent WGPU state setter in the blind execute loop"
)]
struct GpuIndirectStateDelta {
    pipeline: bool,
    material_bind_group: bool,
    object_bind_group: bool,
    vertex_buffers: bool,
    index_buffer: bool,
}

#[derive(Default)]
struct GpuIndirectSubmissionState<'a> {
    pipeline: Option<RenderPipelineId>,
    material_bind_group: Option<DrawBindGroupSlot>,
    object_bind_group: Option<PreparedBindGroupId>,
    vertex_buffers: Option<&'a [DrawVertexBufferBinding]>,
    index_buffer: Option<(DrawBufferSlot, wgpu::IndexFormat)>,
}

impl<'a> GpuIndirectSubmissionState<'a> {
    fn transition(&mut self, batch: GpuIndexedIndirectBatch<'a>) -> GpuIndirectStateDelta {
        let next_index = (batch.index_buffer, batch.index_format);
        let delta = GpuIndirectStateDelta {
            pipeline: self.pipeline != Some(batch.pipeline),
            material_bind_group: self.material_bind_group != Some(batch.material_bind_group),
            object_bind_group: self.object_bind_group != Some(batch.object_bind_group),
            vertex_buffers: self.vertex_buffers != Some(batch.vertex_buffers),
            index_buffer: self.index_buffer != Some(next_index),
        };
        self.pipeline = Some(batch.pipeline);
        self.material_bind_group = Some(batch.material_bind_group);
        self.object_bind_group = Some(batch.object_bind_group);
        self.vertex_buffers = Some(batch.vertex_buffers);
        self.index_buffer = Some(next_index);
        delta
    }
}

/// Submit one compact GPU-indirect stream while retaining the currently bound
/// state across adjacent batches. Every indirect draw remains unconditional;
/// only WGPU setters whose exact physical IDs/slices are unchanged are elided.
fn submit_gpu_indexed_indirect<'pass>(
    pass: &mut wgpu::RenderPass<'pass>,
    submissions: SceneSubmissionResolver<'pass>,
    stream: GpuIndexedIndirectStream<'pass>,
    pipeline_cache: &'pass PipelineCache,
) {
    debug_assert!(!stream.is_empty());
    let mut state = GpuIndirectSubmissionState::default();
    #[cfg(feature = "rdg_bench_support")]
    let mut observed = RdgMeshSubmissionSnapshot::default();

    for batch in stream.batches() {
        debug_assert_ne!(
            batch.instance_table_physical.physical_id, 0,
            "GPU Scene batch lost its exact persistent table identity"
        );
        let delta = state.transition(batch);

        if delta.pipeline {
            pass.set_pipeline(pipeline_cache.get_render_pipeline(batch.pipeline));
            #[cfg(feature = "rdg_bench_support")]
            {
                observed.pipeline_sets += 1;
            }
        }
        if delta.material_bind_group {
            let material_bind_group = submissions.bind_group(batch.material_bind_group);
            pass.set_bind_group(1, &**material_bind_group, &[]);
            #[cfg(feature = "rdg_bench_support")]
            {
                observed.material_bind_group_sets += 1;
            }
        }
        if delta.object_bind_group {
            pass.set_bind_group(
                2,
                submissions.prepared_bind_group(batch.object_bind_group),
                &[],
            );
            #[cfg(feature = "rdg_bench_support")]
            {
                observed.object_bind_group_sets += 1;
            }
        }
        if delta.vertex_buffers {
            for (binding, vertex) in batch.vertex_buffers.iter().enumerate() {
                let buffer = submissions.buffer(vertex.buffer);
                pass.set_vertex_buffer(
                    binding as u32,
                    buffer.slice(vertex.offset..vertex.offset + vertex.size),
                );
                #[cfg(feature = "rdg_bench_support")]
                {
                    observed.vertex_buffer_sets += 1;
                }
            }
        }
        if delta.index_buffer {
            let index_buffer = submissions.buffer(batch.index_buffer);
            pass.set_index_buffer(index_buffer.slice(..), batch.index_format);
            #[cfg(feature = "rdg_bench_support")]
            {
                observed.index_buffer_sets += 1;
            }
        }

        let indirect_arguments = submissions.buffer(batch.indirect_arguments);
        pass.draw_indexed_indirect(indirect_arguments, batch.indirect_offset);
        #[cfg(feature = "rdg_bench_support")]
        {
            observed.gpu_indexed_indirect_draws += 1;
        }
    }
    #[cfg(feature = "rdg_bench_support")]
    submissions.record_mesh_submissions(observed);
}

/// Preserve the CPU-direct backend's original zero-copy command slice and
/// state-change elision. Backend selection happens once before entering this
/// loop; no per-command tag dispatch is introduced.
fn submit_cpu_direct<'pass, const FILTER: u8>(
    pass: &mut wgpu::RenderPass<'pass>,
    submissions: SceneSubmissionResolver<'pass>,
    commands: &'pass [DrawCommand],
    pipeline_cache: &'pass PipelineCache,
) {
    if commands.is_empty() {
        return;
    }

    let mut cur_pipeline: Option<RenderPipelineId> = None;
    let mut cur_bg1: Option<DrawBindGroupSlot> = None;
    let mut cur_bg2: Option<(DrawBindGroupSlot, u32)> = None;
    let mut cur_vertex_b: [Option<DrawVertexBufferBinding>; 8] = [None; 8];
    let mut cur_index_b: Option<(DrawBufferSlot, wgpu::IndexFormat)> = None;
    let mut cur_stencil: Option<u32> = None;
    #[cfg(feature = "rdg_bench_support")]
    let mut observed = RdgMeshSubmissionSnapshot::default();

    for cmd in commands {
        let skip = match FILTER {
            1 => submissions.opaque_source_replaced(cmd.frame_source),
            2 => submissions.opaque_depth_deferred(cmd.frame_source),
            3 => !submissions.opaque_depth_fallback(cmd.frame_source),
            _ => false,
        };
        if skip {
            continue;
        }
        if Some(cmd.pipeline_id) != cur_pipeline {
            pass.set_pipeline(pipeline_cache.get_render_pipeline(cmd.pipeline_id));
            cur_pipeline = Some(cmd.pipeline_id);
            #[cfg(feature = "rdg_bench_support")]
            {
                observed.pipeline_sets += 1;
            }
        }

        if let Some(slot) = cmd.bind_group_1
            && Some(slot) != cur_bg1
        {
            let bind_group = submissions.bind_group(slot);
            pass.set_bind_group(1, &**bind_group, &[]);
            cur_bg1 = Some(slot);
            #[cfg(feature = "rdg_bench_support")]
            {
                observed.material_bind_group_sets += 1;
            }
        }

        if cur_bg2 != Some(cmd.bind_group_2) {
            let (slot, offset) = cmd.bind_group_2;
            let bind_group = submissions.bind_group(slot);
            // A shared binding with a different offset still selects a
            // different object. Elide only the exact unchanged pair; each
            // CPU stream starts with no inherited object state.
            pass.set_bind_group(2, &**bind_group, &[offset]);
            cur_bg2 = Some(cmd.bind_group_2);
            #[cfg(feature = "rdg_bench_support")]
            {
                observed.object_bind_group_sets += 1;
            }
        }

        if cmd.stencil_reference != cur_stencil {
            if let Some(value) = cmd.stencil_reference {
                pass.set_stencil_reference(value);
            }
            cur_stencil = cmd.stencil_reference;
        }

        for (binding, &vertex) in submissions.vertex_buffers(cmd).iter().enumerate() {
            if cur_vertex_b[binding] != Some(vertex) {
                let buffer = submissions.buffer(vertex.buffer);
                pass.set_vertex_buffer(
                    binding as u32,
                    buffer.slice(vertex.offset..vertex.offset + vertex.size),
                );
                cur_vertex_b[binding] = Some(vertex);
                #[cfg(feature = "rdg_bench_support")]
                {
                    observed.vertex_buffer_sets += 1;
                }
            }
        }

        if let Some((slot, format, count)) = cmd.index_buffer {
            if Some((slot, format)) != cur_index_b {
                let buffer = submissions.buffer(slot);
                pass.set_index_buffer(buffer.slice(..), format);
                cur_index_b = Some((slot, format));
                #[cfg(feature = "rdg_bench_support")]
                {
                    observed.index_buffer_sets += 1;
                }
            }
            pass.draw_indexed(
                cmd.index_first..cmd.index_first + count,
                0,
                cmd.instance_range.clone(),
            );
            #[cfg(feature = "rdg_bench_support")]
            {
                observed.cpu_indexed_draws += 1;
            }
        } else {
            pass.draw(cmd.vertex_range.clone(), cmd.instance_range.clone());
            #[cfg(feature = "rdg_bench_support")]
            {
                observed.cpu_nonindexed_draws += 1;
            }
        }
        #[cfg(feature = "rdg_bench_support")]
        {
            observed.cpu_instances += u64::from(cmd.instance_range.end - cmd.instance_range.start);
        }
    }
    #[cfg(feature = "rdg_bench_support")]
    submissions.record_mesh_submissions(observed);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn test_buffer_slot() -> DrawBufferSlot {
        // SAFETY: this opaque slot is an integer-only value and is never
        // resolved through a DrawPlanStore in the state-transition unit test.
        unsafe { std::mem::zeroed() }
    }

    fn test_vertex_binding(offset: u64, size: u64) -> DrawVertexBufferBinding {
        DrawVertexBufferBinding {
            buffer: test_buffer_slot(),
            offset,
            size,
        }
    }

    fn test_bind_group_slot() -> DrawBindGroupSlot {
        // SAFETY: this opaque slot contains one integer with no invalid bit
        // pattern and is compared only as copied identity metadata.
        unsafe { std::mem::zeroed() }
    }

    fn test_prepared_bind_group() -> PreparedBindGroupId {
        // SAFETY: this opaque ID contains integer identity fields only and is
        // never resolved by the test.
        unsafe { std::mem::zeroed() }
    }

    fn batch(pipeline: u32, vertices: &[DrawVertexBufferBinding]) -> GpuIndexedIndirectBatch<'_> {
        GpuIndexedIndirectBatch {
            pipeline: RenderPipelineId(pipeline),
            vertex_buffers: vertices,
            index_buffer: test_buffer_slot(),
            index_format: wgpu::IndexFormat::Uint32,
            material_bind_group: test_bind_group_slot(),
            object_bind_group: test_prepared_bind_group(),
            indirect_arguments: test_buffer_slot(),
            indirect_offset: 0,
            // SAFETY: this integer/newtype identity token is compared only by
            // the transition test and never reaches execute or the registry.
            instance_table_physical: unsafe { std::mem::zeroed() },
        }
    }

    #[test]
    fn gpu_indirect_state_elides_identical_adjacent_setters_only() {
        let vertices = [test_vertex_binding(0, 32)];
        let changed_vertices = [test_vertex_binding(0, 32), test_vertex_binding(32, 32)];
        let mut state = GpuIndirectSubmissionState::default();

        assert_eq!(
            state.transition(batch(1, &vertices)),
            GpuIndirectStateDelta {
                pipeline: true,
                material_bind_group: true,
                object_bind_group: true,
                vertex_buffers: true,
                index_buffer: true,
            }
        );
        assert_eq!(
            state.transition(batch(1, &vertices)),
            GpuIndirectStateDelta {
                pipeline: false,
                material_bind_group: false,
                object_bind_group: false,
                vertex_buffers: false,
                index_buffer: false,
            }
        );
        // A shared physical page does not make two geometry ranges the same
        // vertex binding. Both a changed start and a changed end must rebind.
        let changed_offset = [test_vertex_binding(16, 32)];
        let delta = state.transition(batch(1, &changed_offset));
        assert!(delta.vertex_buffers);
        assert!(
            !delta.pipeline
                && !delta.material_bind_group
                && !delta.object_bind_group
                && !delta.index_buffer
        );
        assert!(!state.transition(batch(1, &changed_offset)).vertex_buffers);
        let changed_size = [test_vertex_binding(16, 16)];
        assert!(state.transition(batch(1, &changed_size)).vertex_buffers);
        assert_eq!(
            state.transition(batch(2, &changed_vertices)),
            GpuIndirectStateDelta {
                pipeline: true,
                material_bind_group: false,
                object_bind_group: false,
                vertex_buffers: true,
                index_buffer: false,
            }
        );
    }
}
