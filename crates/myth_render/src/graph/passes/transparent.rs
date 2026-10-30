//! RDG Transparent Render Pass
//!
//! Draws transparent objects to the scene color buffer.  The colour target
//! is received as an SSA (Static Single Assignment) alias: the pass reads
//! the previous colour version and writes a *new* logical version that
//! shares the same physical GPU memory, producing a clean DAG edge
//! (e.g. Skybox → Transparent) without reliance on `add_pass` order.
//!
//! # MSAA Support
//!
//! When hardware MSAA is active in the HighFidelity path, this pass
//! continues rendering into the MSAA surface and resolves to a dedicated
//! single-sample HDR buffer (`Scene_Color_HDR_Final`).  If this pass is
//! the last user of the MSAA surface, the RDG lifetime system
//! automatically deduces `StoreOp::Discard`, releasing the large
//! multi-sampled allocation with zero VRAM bandwidth waste.
//!
//! # RDG Slots (explicit wiring, SSA model)
//!
//! | Slot              | Direction | Notes |
//! |--------------------|-----------|-------|
//! | `in_color`         | read      | Previous colour version (from Skybox / Opaque) |
//! | `out_color`        | write     | New colour version (SSA alias of `in_color`) |
//! | `depth_target`     | read / mutate | Depth buffer for testing and optional material depth writes |
//! | `resolve_target`   | write     | Optional single-sample HDR for MSAA resolve |
//! | `transmission_input` | read    | Optional transmission texture |
//! | `ssao_input`       | read      | Optional SSAO texture |
//!
//! # Draw Order
//!
//! Transparent commands are sorted back-to-front for correct alpha blending.

use crate::core::binding::PreparedBindGroupId;
use crate::core::gpu::GlobalStateKey;
use crate::graph::composer::GraphBuilderContext;
use crate::graph::core::scene_submission::{SceneSubmissionKey, SceneSubmissionPlanId};
use crate::graph::core::{
    ClusteredScreenBindings, ExecuteContext, PassNode, PrepareContext, RenderTargetOps,
    TextureNodeId, build_screen_bind_group,
};
use crate::graph::passes::draw::{submit_scene_submission, submit_scene_submission_range};

// ─── Feature ───────────────────────────────────────────────────────────

pub struct TransparentFeature;

/// Logical outputs of the transparent scene pass.
///
/// `active_depth` is the exact next SSA version when any submitted transparent
/// material may write depth; otherwise it is the unchanged input version.
#[must_use = "SSA Graph: propagate both transparent color and active depth outputs"]
#[derive(Debug, Clone, Copy)]
pub struct TransparentOutputs {
    /// Scene-colour version produced by the pass (or its MSAA resolve target).
    pub color: TextureNodeId,
    /// Exact logical depth version after transparent rendering.
    ///
    /// This inherits the input depth texture's sample count and usages. In an
    /// MSAA frame it is normally render-attachment-only and must not be treated
    /// as a sampleable depth texture without an explicit resolve/copy path.
    pub active_depth: TextureNodeId,
}

impl Default for TransparentFeature {
    fn default() -> Self {
        Self::new()
    }
}

impl TransparentFeature {
    #[must_use]
    pub fn new() -> Self {
        Self
    }

    /// Builds the transparent pass node and inserts it into the graph.
    ///
    /// Creates an SSA alias of `color_target` so that the dependency on
    /// the previous colour writer (Skybox / Opaque) is locked by graph
    /// edges.  In MSAA mode a dedicated single-sample resolve target is
    /// also registered.
    ///
    /// Conservatively declares a depth write because public callers do not own
    /// the renderer's exact visible-material classification. Both logical
    /// outputs are returned so downstream passes cannot accidentally combine
    /// the new colour version with a stale depth version.
    ///
    /// `outputs.color` is the MSAA resolve target when MSAA is enabled and the
    /// mutated colour alias otherwise. `outputs.active_depth` is always the
    /// exact depth SSA version that follows this pass.
    pub fn add_to_graph<'a>(
        &'a self,
        ctx: &mut GraphBuilderContext<'a, '_>,
        global_state_key: GlobalStateKey,
        color_target: TextureNodeId,
        depth_target: TextureNodeId,
        transmission_tex: Option<TextureNodeId>,
        ssao_tex: Option<TextureNodeId>,
        shadow_tex: Option<TextureNodeId>,
        shadow_cube_tex: Option<TextureNodeId>,
        scene_lighting: ClusteredScreenBindings,
    ) -> TransparentOutputs {
        self.add_to_graph_with_depth_access(
            ctx,
            global_state_key,
            color_target,
            depth_target,
            transmission_tex,
            ssao_tex,
            shadow_tex,
            shadow_cube_tex,
            scene_lighting,
            true,
            true,
        )
    }

    /// Internal exact-access entry point used by the frame Composer.
    #[allow(
        clippy::too_many_arguments,
        clippy::unused_self,
        reason = "the stateless Feature facade keeps pass construction uniform with stateful Features"
    )]
    pub(crate) fn add_to_graph_with_depth_access<'a>(
        &'a self,
        ctx: &mut GraphBuilderContext<'a, '_>,
        global_state_key: GlobalStateKey,
        color_target: TextureNodeId,
        depth_target: TextureNodeId,
        transmission_tex: Option<TextureNodeId>,
        ssao_tex: Option<TextureNodeId>,
        shadow_tex: Option<TextureNodeId>,
        shadow_cube_tex: Option<TextureNodeId>,
        scene_lighting: ClusteredScreenBindings,
        has_draws: bool,
        transparent_writes_depth: bool,
    ) -> TransparentOutputs {
        self.add_range_to_graph_with_depth_access(
            ctx,
            global_state_key,
            color_target,
            depth_target,
            transmission_tex,
            ssao_tex,
            shadow_tex,
            shadow_cube_tex,
            scene_lighting,
            has_draws,
            transparent_writes_depth,
            None,
        )
    }

    /// Internal sorted-queue segment. All segments retain one finalized draw
    /// plan while color/depth SSA edges place custom work between them.
    #[allow(clippy::too_many_arguments, clippy::unused_self)]
    pub(crate) fn add_range_to_graph_with_depth_access<'a>(
        &'a self,
        ctx: &mut GraphBuilderContext<'a, '_>,
        global_state_key: GlobalStateKey,
        color_target: TextureNodeId,
        depth_target: TextureNodeId,
        transmission_tex: Option<TextureNodeId>,
        ssao_tex: Option<TextureNodeId>,
        shadow_tex: Option<TextureNodeId>,
        shadow_cube_tex: Option<TextureNodeId>,
        scene_lighting: ClusteredScreenBindings,
        has_draws: bool,
        transparent_writes_depth: bool,
        sort_range: Option<std::ops::Range<u64>>,
    ) -> TransparentOutputs {
        assert!(
            sort_range.is_none() || ctx.frame_config.msaa_samples == 1,
            "transparent sort-depth segments require single-sample attachments"
        );
        let fc = ctx.frame_config;
        // With MSAA this pass still owns the final resolve, even without draws.
        // Single-sample empty passes must not keep an otherwise unused depth
        // producer alive through a redundant color SSA mutation.
        if !has_draws && fc.msaa_samples == 1 {
            return TransparentOutputs {
                color: color_target,
                active_depth: depth_target,
            };
        }
        let scene_submission = ctx
            .graph
            .reserve_scene_submission(SceneSubmissionKey::Transparent);

        ctx.graph.add_pass("Transparent_Pass", |builder| {
            builder.demand_global_state(global_state_key);
            builder.demand_scene_submission(scene_submission);
            let color_output = builder.mutate_texture(color_target, "Scene_Color_Transparent");

            let resolve_target = if fc.msaa_samples > 1 {
                let desc = fc.create_render_target_desc(
                    wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_SRC,
                );
                Some(builder.create_texture("Scene_Color_HDR_Final", desc))
            } else {
                None
            };

            let depth_output = if transparent_writes_depth {
                builder.mutate_texture(depth_target, "Scene_Depth_Transparent")
            } else {
                builder.read_texture(depth_target);
                depth_target
            };

            if let Some(tx) = transmission_tex {
                builder.read_texture(tx);
            }
            if let Some(ssao) = ssao_tex {
                builder.read_texture(ssao);
            }
            if let Some(shadow) = shadow_tex {
                builder.read_texture(shadow);
            }
            if let Some(shadow_cube) = shadow_cube_tex {
                builder.read_texture(shadow_cube);
            }
            if let Some(light_metadata) = scene_lighting.light_metadata {
                builder.read_buffer(light_metadata);
            }
            if let Some(lights) = scene_lighting.lights {
                builder.read_buffer(lights);
            }
            if let Some(params) = scene_lighting.params {
                builder.read_buffer(params);
            }
            if let Some(records) = scene_lighting.records {
                builder.read_buffer(records);
            }
            if let Some(indices) = scene_lighting.light_indices {
                builder.read_buffer(indices);
            }
            if let Some(transmittance) = scene_lighting.atmosphere_transmittance {
                builder.read_texture(transmittance);
            }
            if let Some(bake_params) = scene_lighting.atmosphere_bake_params {
                builder.read_buffer(bake_params);
            }

            let result = resolve_target.unwrap_or(color_output);

            let mut node = TransparentPassNode::new(
                color_target,
                color_output,
                depth_output,
                resolve_target,
                transmission_tex,
                ssao_tex,
                shadow_tex,
                shadow_cube_tex,
                scene_lighting,
                scene_submission,
            );
            node.sort_range = sort_range;

            (
                node,
                TransparentOutputs {
                    color: result,
                    active_depth: depth_output,
                },
            )
        })
    }
}

// ─── Pass Node ─────────────────────────────────────────────────────────

pub struct TransparentPassNode {
    out_color: TextureNodeId,
    depth_target: TextureNodeId,
    resolve_target: Option<TextureNodeId>,
    transmission_input: Option<TextureNodeId>,
    ssao_input: Option<TextureNodeId>,
    shadow_input: Option<TextureNodeId>,
    shadow_cube_input: Option<TextureNodeId>,
    scene_lighting: ClusteredScreenBindings,
    scene_submission: SceneSubmissionPlanId,
    screen_bind_group: Option<PreparedBindGroupId>,
    sort_range: Option<std::ops::Range<u64>>,
}

impl TransparentPassNode {
    #[must_use]
    fn new(
        _in_color: TextureNodeId,
        out_color: TextureNodeId,
        depth_target: TextureNodeId,
        resolve_target: Option<TextureNodeId>,
        transmission_input: Option<TextureNodeId>,
        ssao_input: Option<TextureNodeId>,
        shadow_input: Option<TextureNodeId>,
        shadow_cube_input: Option<TextureNodeId>,
        scene_lighting: ClusteredScreenBindings,
        scene_submission: SceneSubmissionPlanId,
    ) -> Self {
        Self {
            out_color,
            depth_target,
            resolve_target,
            transmission_input,
            ssao_input,
            shadow_input,
            shadow_cube_input,
            scene_lighting,
            scene_submission,
            screen_bind_group: None,
            sort_range: None,
        }
    }
}

impl<'a> PassNode<'a> for TransparentPassNode {
    fn prepare(&mut self, ctx: &mut PrepareContext<'a>) {
        let bg = build_screen_bind_group(
            ctx,
            self.transmission_input,
            self.ssao_input,
            self.shadow_input,
            self.shadow_cube_input,
            self.scene_lighting,
        );
        self.screen_bind_group = Some(bg);
    }

    fn execute(&self, ctx: &ExecuteContext, encoder: &mut wgpu::CommandEncoder) {
        let gpu_global_bind_group = ctx.global_bind_group.expect(
            "Transparent_Pass scene Global Group 0 is missing; its demand was not declared or finalized",
        );

        let color_att =
            ctx.get_color_attachment(self.out_color, RenderTargetOps::Load, self.resolve_target);
        let depth_att = ctx.get_depth_stencil_attachment(self.depth_target, 0.0);

        let pass_desc = wgpu::RenderPassDescriptor {
            label: Some("Transparent Pass"),
            color_attachments: &[color_att],
            depth_stencil_attachment: depth_att,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        };

        let raw_pass = encoder.begin_render_pass(&pass_desc);
        let mut pass = raw_pass;

        pass.set_bind_group(0, gpu_global_bind_group, &[]);

        let screen_bg = ctx.resolve_prepared_bind_group(self.screen_bind_group.unwrap());
        pass.set_bind_group(3, screen_bg, &[]);

        if let Some(range) = &self.sort_range {
            submit_scene_submission_range(
                &mut pass,
                ctx.scene_submissions,
                self.scene_submission,
                ctx.pipeline_cache,
                range.clone(),
            );
        } else {
            submit_scene_submission(
                &mut pass,
                ctx.scene_submissions,
                self.scene_submission,
                ctx.pipeline_cache,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::core::graph::FrameConfig;
    use crate::graph::core::{FrameArena, GraphStorage, RenderGraph, TextureDesc};

    struct TestNode;

    impl PassNode<'_> for TestNode {
        fn execute(&self, _ctx: &ExecuteContext, _encoder: &mut wgpu::CommandEncoder) {}
    }

    fn frame_config() -> FrameConfig {
        FrameConfig {
            width: 320,
            height: 180,
            depth_format: wgpu::TextureFormat::Depth32Float,
            msaa_samples: 1,
            surface_format: wgpu::TextureFormat::Bgra8UnormSrgb,
            hdr_format: crate::HDR_TEXTURE_FORMAT,
        }
    }

    fn texture_desc(format: wgpu::TextureFormat) -> TextureDesc {
        TextureDesc::new_2d(
            16,
            16,
            format,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
        )
    }

    fn add_scene_targets(graph: &mut RenderGraph<'_>) -> (TextureNodeId, TextureNodeId) {
        let color = graph.add_pass("Transparent_Test_Color", |builder| {
            let output =
                builder.create_texture("Scene_Color", texture_desc(crate::HDR_TEXTURE_FORMAT));
            (TestNode, output)
        });
        let depth = graph.add_pass("Transparent_Test_Depth", |builder| {
            let output = builder.create_texture(
                "Scene_Depth",
                texture_desc(wgpu::TextureFormat::Depth32Float),
            );
            (TestNode, output)
        });
        (color, depth)
    }

    fn add_transparent<'a>(
        feature: &'a TransparentFeature,
        graph: &mut RenderGraph<'a>,
        config: &FrameConfig,
        color: TextureNodeId,
        depth: TextureNodeId,
        writes_depth: bool,
    ) -> TransparentOutputs {
        let mut ctx = GraphBuilderContext::new(graph, config, 0);
        feature.add_to_graph_with_depth_access(
            &mut ctx,
            GlobalStateKey::new(1, 1),
            color,
            depth,
            None,
            None,
            None,
            None,
            ClusteredScreenBindings::default(),
            true,
            writes_depth,
        )
    }

    fn transparent_pass_index(graph: &RenderGraph<'_>) -> usize {
        graph
            .storage
            .passes
            .iter()
            .position(|pass| pass.name == "Transparent_Pass")
            .expect("transparent pass missing")
    }

    #[test]
    fn depth_tested_effect_bridges_two_native_transparent_segments() {
        let feature = TransparentFeature::new();
        let config = frame_config();
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = RenderGraph::new(&mut storage, &arena);
        let (color, depth) = add_scene_targets(&mut graph);
        let shared_plan = graph.reserve_scene_submission(SceneSubmissionKey::Transparent);
        let first_index = graph.storage.passes.len();
        let first = feature.add_range_to_graph_with_depth_access(
            &mut GraphBuilderContext::new(&mut graph, &config, 0),
            GlobalStateKey::new(1, 1),
            color,
            depth,
            None,
            None,
            None,
            None,
            ClusteredScreenBindings::default(),
            true,
            false,
            Some(0..100),
        );
        let effect_index = graph.storage.passes.len();
        let (effect_color, effect_depth) =
            graph.add_pass("Transparent_Segment_Effect", |builder| {
                let color = builder.mutate_texture(first.color, "Segment_Effect_Color");
                let depth = builder.mutate_texture(first.active_depth, "Segment_Effect_Depth");
                (TestNode, (color, depth))
            });
        let second_index = graph.storage.passes.len();
        let second = feature.add_range_to_graph_with_depth_access(
            &mut GraphBuilderContext::new(&mut graph, &config, 0),
            GlobalStateKey::new(1, 1),
            effect_color,
            effect_depth,
            None,
            None,
            None,
            None,
            ClusteredScreenBindings::default(),
            true,
            true,
            Some(100..u64::MAX),
        );
        assert_eq!(
            shared_plan,
            graph.reserve_scene_submission(SceneSubmissionKey::Transparent)
        );
        assert!(
            graph
                .storage
                .pass_reads(second_index)
                .contains(&effect_depth.erase())
        );
        assert_ne!(second.active_depth, effect_depth);
        graph.add_pass("Transparent_Segment_Root", |builder| {
            builder.read_texture(second.color);
            builder.read_texture(second.active_depth);
            builder.mark_side_effect();
            (TestNode, ())
        });
        graph.compile_topology();
        let position = |index| {
            graph
                .storage
                .execution_queue
                .iter()
                .position(|&i| i == index)
                .unwrap()
        };
        assert!(position(first_index) < position(effect_index));
        assert!(position(effect_index) < position(second_index));
    }

    #[test]
    fn read_only_plan_preserves_exact_depth_version_without_alias() {
        let feature = TransparentFeature::new();
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = RenderGraph::new(&mut storage, &arena);
        let (color, depth) = add_scene_targets(&mut graph);
        let outputs = add_transparent(&feature, &mut graph, &frame_config(), color, depth, false);
        let pass_index = transparent_pass_index(&graph);

        assert_eq!(outputs.active_depth, depth);
        assert!(
            graph
                .storage
                .pass_reads(pass_index)
                .contains(&depth.erase())
        );
        assert!(
            !graph.storage.passes[pass_index]
                .writes
                .contains(&depth.erase())
        );
        assert!(
            graph
                .storage
                .resources
                .iter()
                .all(|resource| resource.name != "Scene_Depth_Transparent")
        );
    }

    #[test]
    fn depth_writing_plan_produces_next_alias_and_waits_for_old_readers() {
        let feature = TransparentFeature::new();
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = RenderGraph::new(&mut storage, &arena);
        let (color, depth) = add_scene_targets(&mut graph);
        let outputs = add_transparent(&feature, &mut graph, &frame_config(), color, depth, true);
        let pass_index = transparent_pass_index(&graph);
        let output_record = &graph.storage.resources[outputs.active_depth.index() as usize];
        let input_record = &graph.storage.resources[depth.index() as usize];

        assert_ne!(outputs.active_depth, depth);
        assert!(
            graph
                .storage
                .pass_reads(pass_index)
                .contains(&depth.erase())
        );
        assert!(
            graph.storage.passes[pass_index]
                .writes
                .contains(&outputs.active_depth.erase())
        );
        assert_eq!(output_record.name, "Scene_Depth_Transparent");
        assert_eq!(output_record.producer, Some(pass_index));
        assert_eq!(output_record.alias_of, Some(depth.erase()));
        assert_eq!(output_record.ssa_version(), input_record.ssa_version() + 1);

        let late_reader_index = graph.storage.passes.len();
        graph.add_pass("Transparent_Test_Old_Depth_Reader", |builder| {
            builder.read_texture(depth);
            builder.mark_side_effect();
            (TestNode, ())
        });
        graph.add_pass("Transparent_Test_Root", |builder| {
            builder.read_texture(outputs.color);
            builder.read_texture(outputs.active_depth);
            builder.mark_side_effect();
            (TestNode, ())
        });
        graph.compile_topology();

        let position = |name: &str| {
            graph
                .storage
                .execution_queue
                .iter()
                .position(|&index| graph.storage.passes[index].name == name)
                .unwrap_or_else(|| panic!("{name} missing from execution queue"))
        };
        assert!(
            position("Transparent_Test_Old_Depth_Reader") < position("Transparent_Pass"),
            "the in-place depth writer must wait for every live old-version reader"
        );
        assert!(position("Transparent_Pass") < position("Transparent_Test_Root"));
        assert!(
            graph
                .storage
                .pass_physical_dependencies(pass_index)
                .contains(&late_reader_index),
            "the late old-version reader must become a physical WAR prerequisite"
        );
    }

    #[test]
    fn marker_then_transparent_forms_one_linear_depth_ssa_chain() {
        let feature = TransparentFeature::new();
        let mut storage = GraphStorage::new();
        let arena = FrameArena::new();
        let mut graph = RenderGraph::new(&mut storage, &arena);
        let (color, depth) = add_scene_targets(&mut graph);
        let marker_depth = graph.add_pass("Marker", |builder| {
            let output = builder.mutate_texture(depth, "Scene_Depth_Marker");
            (TestNode, output)
        });
        let outputs = add_transparent(
            &feature,
            &mut graph,
            &frame_config(),
            color,
            marker_depth,
            true,
        );
        let pass_index = transparent_pass_index(&graph);
        let output_record = &graph.storage.resources[outputs.active_depth.index() as usize];
        let marker_record = &graph.storage.resources[marker_depth.index() as usize];

        assert!(
            graph
                .storage
                .pass_reads(pass_index)
                .contains(&marker_depth.erase())
        );
        assert!(
            !graph
                .storage
                .pass_reads(pass_index)
                .contains(&depth.erase())
        );
        assert_eq!(output_record.alias_of, Some(depth.erase()));
        assert_eq!(output_record.ssa_version(), marker_record.ssa_version() + 1);

        graph.add_pass("Transparent_Test_Root", |builder| {
            builder.read_texture(outputs.color);
            builder.read_texture(outputs.active_depth);
            builder.mark_side_effect();
            (TestNode, ())
        });
        graph.compile_topology();
    }
}
