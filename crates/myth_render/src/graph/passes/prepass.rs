//! Prepass Feature + Ephemeral PassNode
//!
//! - **`PrepassFeature`** (long-lived): owns its cross-frame pipeline L1.
//! - **`PrepassSnapshot`**: carries only scene identity and output flags.
//! - **`PrepassPassNode`** (ephemeral per-frame): gathers exact CPU recipes
//!   after surviving DPE; the scene coordinator derives pipelines and commands.
//!
//! # RDG Slots (explicit wiring)
//!
//! - `scene_depth`: Scene depth buffer (created & returned by `add_to_graph`)
//! - `scene_normals`: Optional normal buffer (created & returned by `add_to_graph`)
//! - `feature_id`: Optional feature-ID buffer (created & returned by `add_to_graph`)
//! - `velocity_buffer`: Optional velocity buffer for TAA (created & returned by `add_to_graph`)

use rustc_hash::FxHashMap;

use crate::core::gpu::GlobalStateKey;
use crate::graph::composer::GraphBuilderContext;
use crate::graph::core::scene_submission::{SceneSubmissionKey, SceneSubmissionPlanId};
use crate::graph::core::{
    ExecuteContext, PassNode, PrepareContext, RenderTargetOps, TextureDesc, TextureNodeId,
};
use crate::graph::passes::draw::{
    submit_fallback_depth_submission, submit_native_depth_submission, submit_scene_submission,
};
use crate::graph::scene_pipeline_coordinator::resolve_prepared_source_for_frame;
use crate::graph::scene_pipeline_prepare::PrepassPipelineL1Key;
use crate::pipeline::RenderPipelineId;
use myth_resources::material::{AlphaMode, Side};

/// View normals retain sub-degree changes as the camera rotates. Eight-bit
/// storage makes a planar mirror's reflected direction jump between bins.
/// Keep the existing [-1,1] -> [0,1] encoding and alpha validity contract.
pub(crate) const NORMAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Feature ID texture format — Rg8Uint.
pub(crate) const FEATURE_ID_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg8Uint;

/// XY: unjittered UV motion; Z: predicted previous device depth; W: validity.
pub(crate) const VELOCITY_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;

/// Lightweight graph-build snapshot for one Prepass variant.
///
/// Physical layouts, generated WGSL, assets, and pipelines are deliberately
/// resolved only by a live [`PrepassPassNode`] during prepare.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "Projection selection and optional output attachments are independent prepass flags"
)]
pub struct PrepassSnapshot {
    global_state_key: GlobalStateKey,
    unjittered: bool,
    outline_mask: bool,
    outline_occlusion: bool,
    needs_normal: bool,
    needs_feature_id: bool,
    needs_velocity: bool,
}

/// Outputs produced by the Prepass, returned to the Composer for
/// explicit downstream wiring.
#[must_use = "SSA Graph: You must use the outputs of prepass to wire downstream passes!"]
pub struct PrepassOutputs {
    /// Single-sample scene depth (written by the prepass).
    pub scene_depth: TextureNodeId,
    /// View-space normals (if screen-space effects require them).
    pub scene_normals: Option<TextureNodeId>,
    /// Feature-ID colour attachment for screen-space subsurface scattering.
    pub feature_id: Option<TextureNodeId>,
    /// Screen-space velocity buffer for TAA reprojection (`None` when
    /// TAA is not active). Format: `Rgba16Float`; ZW carry previous depth/validity.
    pub velocity_buffer: Option<TextureNodeId>,
}

// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// Feature (long-lived, stored in RenderFeatures)
// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

/// Long-lived prepass feature.
///
/// The Feature owns only cross-frame derived pipeline IDs. A live
/// [`PrepassPassNode`] gathers exact recipes after DPE; the scene coordinator
/// compiles missing variants and publishes accepted IDs back into this L1.
pub struct PrepassFeature {
    /// Feature-local L1 over canonical Prepass inputs. It is intentionally
    /// independent from a main-pass pipeline ID, so a Prepass-only live graph
    /// never has to create an otherwise dead Opaque pipeline.
    local_cache: FxHashMap<PrepassPipelineL1Key, RenderPipelineId>,
}

impl Default for PrepassFeature {
    fn default() -> Self {
        Self::new()
    }
}

impl PrepassFeature {
    #[must_use]
    pub fn new() -> Self {
        Self {
            local_cache: FxHashMap::default(),
        }
    }

    /// Replay only deferred cohorts whose early custom pass did not confirm.
    /// The original immutable depth commands and physical owners stay live.
    pub(crate) fn add_deferred_depth_fill(
        ctx: &mut GraphBuilderContext<'_, '_>,
        scene_submission: SceneSubmissionPlanId,
        global_state_key: GlobalStateKey,
        depth: TextureNodeId,
    ) -> TextureNodeId {
        ctx.graph
            .add_pass("Opaque_Replacement_Depth_Fallback", |builder| {
                builder.demand_global_state(global_state_key);
                builder.demand_scene_submission(scene_submission);
                let depth = builder.mutate_texture(depth, "Opaque_Replacement_Complete_Depth");
                (
                    DeferredDepthFill {
                        depth,
                        scene_submission,
                    },
                    depth,
                )
            })
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn cached_pipeline_count(&self) -> usize {
        self.local_cache.len()
    }

    /// Capture the scene/output identity without touching physical resources.
    #[must_use]
    pub const fn extract(
        &self,
        global_state_key: GlobalStateKey,
        needs_normal: bool,
        needs_feature_id: bool,
        needs_velocity: bool,
    ) -> PrepassSnapshot {
        PrepassSnapshot {
            global_state_key,
            unjittered: false,
            outline_mask: false,
            outline_occlusion: false,
            needs_normal,
            needs_feature_id,
            needs_velocity,
        }
    }

    /// Depth coverage for layers drawn after temporal resolve. These layers
    /// use the unjittered camera and cannot depth-test against jittered edges.
    #[must_use]
    pub const fn extract_unjittered_depth(
        &self,
        global_state_key: GlobalStateKey,
    ) -> PrepassSnapshot {
        PrepassSnapshot {
            global_state_key,
            unjittered: true,
            outline_mask: false,
            outline_occlusion: false,
            needs_normal: false,
            needs_feature_id: false,
            needs_velocity: false,
        }
    }

    /// Gather exact Prepass recipes from CPU intents and graph-attempt source
    /// records. This phase performs no physical resource creation or L1 write.
    fn gather_submission(
        &self,
        ctx: &mut PrepareContext<'_>,
        snapshot: PrepassSnapshot,
        submission: SceneSubmissionPlanId,
    ) {
        if !ctx.scene_draws.submission_is_cpu_direct(submission) {
            return;
        }
        let render_lists = ctx.scene_draws.render_lists;
        let extracted_scene = ctx.scene_draws.extracted_scene;
        let prepared_draws = ctx.scene_draws.prepared_draws;
        let geometry_frames = ctx.scene_draws.geometry_frames;
        let material_frames = ctx.scene_draws.material_frames;
        let object_interfaces = ctx.scene_draws.object_interfaces;
        let depth_format = ctx.scene_draws.depth_format;
        let pipeline_settings_version = ctx.scene_draws.pipeline_settings_version;

        let Some(gpu_world) = ctx.global_states.get(snapshot.global_state_key) else {
            return;
        };
        let global_layout_id = gpu_world.layout_id;
        let global_binding_interface_id = gpu_world.binding_interface_id;
        let scene_defines_hash = extracted_scene.scene_defines.compute_hash();

        let intents = if snapshot.outline_mask {
            &render_lists.outline
        } else if snapshot.outline_occlusion {
            &render_lists.outline_occlusion
        } else {
            &render_lists.opaque
        };
        for (intent_index, intent) in intents.iter().enumerate() {
            let Some((prepared_source, resolved)) = resolve_prepared_source_for_frame(
                intent.source,
                prepared_draws,
                geometry_frames,
                material_frames,
                object_interfaces,
                render_lists,
                extracted_scene,
            ) else {
                continue;
            };
            let extracted_item = resolved.item;
            let geometry = resolved.geometry;
            let geometry_physical = resolved.geometry_physical;
            let material = resolved.material;
            let object_interface = resolved.object_interface;
            if (extracted_item.geometry, extracted_item.material)
                != (intent.geometry_handle, intent.material_handle)
            {
                continue;
            }
            let material_pipeline = material.pipeline();
            let shader_source_identity =
                material_pipeline.depth_shader_identity(ctx.shader_manager);
            let material_settings = material_pipeline.settings();
            let material_interface = material.interface();
            if matches!(
                material_settings.alpha_mode,
                AlphaMode::Blend | AlphaMode::BlendMask
            ) || material_pipeline.use_transmission()
                || (!snapshot.outline_mask
                    && !snapshot.outline_occlusion
                    && !material_pipeline.writes_scene_depth())
            {
                continue;
            }

            let cull_mode = match material_settings.side {
                Side::Front => Some(wgpu::Face::Back),
                Side::Back => Some(wgpu::Face::Front),
                Side::Double => None,
            };
            let front_face = if extracted_item.item_variant_flags & 0x1 != 0 {
                wgpu::FrontFace::Cw
            } else {
                wgpu::FrontFace::Ccw
            };
            let l1_key = PrepassPipelineL1Key {
                geometry_handle: intent.geometry_handle,
                geometry_asset_version: geometry.key.asset_version,
                geometry_asset_identity: geometry.key.asset_identity,
                geometry_layout_version: geometry.key.layout_version,
                material_handle: intent.material_handle,
                material_asset_version: material.asset_version(),
                material_asset_identity: material.asset_identity(),
                material_version: material.material_version(),
                item_variants: extracted_item.item_variant_flags,
                item_shader_features: extracted_item.item_shader_features,
                shader_source_identity,
                scene_defines_hash,
                pipeline_settings_version,
                global_binding_interface_id,
                material_binding_interface_id: material_interface.binding_interface_id,
                object_binding_interface_id: object_interface.binding_interface_id,
                vertex_layout_id: geometry_physical.layout_id,
                bind_group_layout_ids: [
                    global_layout_id,
                    material_interface.layout_id,
                    object_interface.layout_id,
                ],
                depth_format,
                topology: geometry.topology,
                cull_mode,
                front_face,
                unjittered: snapshot.unjittered,
                needs_normal: snapshot.needs_normal,
                needs_feature_id: snapshot.needs_feature_id,
                needs_velocity: snapshot.needs_velocity,
            };

            let cached = self.local_cache.get(&l1_key).copied();
            ctx.scene_draws.push_prepass_recipe(
                submission,
                intent_index,
                prepared_source,
                l1_key,
                cached,
                intent.material_index,
                intent.distance_sq,
            );
        }
    }

    /// Rasterize the selected opaque mesh group to single-sample, unjittered
    /// depth. Reuses material alpha clipping, skinning, morph targets, culling
    /// and object transforms from the normal prepass. The CPU-direct semantic
    /// plan remains independent of GPU ownership in the Main pass.
    pub(crate) fn add_outline_mask_to_graph<'a>(
        &'a mut self,
        ctx: &mut GraphBuilderContext<'a, '_>,
        global_state_key: GlobalStateKey,
    ) -> TextureNodeId {
        let snapshot = PrepassSnapshot {
            outline_mask: true,
            ..self.extract_unjittered_depth(global_state_key)
        };
        let submission = ctx
            .graph
            .reserve_scene_submission(SceneSubmissionKey::OutlineMask);
        self.add_to_graph(ctx, submission, snapshot).scene_depth
    }

    /// Complete opaque depth for BasicForward selection occlusion. Unlike the
    /// regular prepass, this direct plan includes GPU Main-owned meshes.
    pub(crate) fn add_outline_occlusion_to_graph<'a>(
        &'a mut self,
        ctx: &mut GraphBuilderContext<'a, '_>,
        global_state_key: GlobalStateKey,
    ) -> TextureNodeId {
        let snapshot = PrepassSnapshot {
            outline_occlusion: true,
            ..self.extract_unjittered_depth(global_state_key)
        };
        let submission = ctx
            .graph
            .reserve_scene_submission(SceneSubmissionKey::OutlineOcclusion);
        self.add_to_graph(ctx, submission, snapshot).scene_depth
    }

    /// Build the ephemeral pass node, register resources, and insert it
    /// into the graph.
    ///
    /// All shared resources (`Scene_Depth`, `Scene_Normals`, `Feature_ID`)
    /// are created here so the Composer can wire them to downstream passes
    /// via explicit [`TextureNodeId`] connections.
    pub(crate) fn add_to_graph<'a>(
        &'a mut self,
        ctx: &mut GraphBuilderContext<'a, '_>,
        scene_submission: SceneSubmissionPlanId,
        snapshot: PrepassSnapshot,
    ) -> PrepassOutputs {
        let fc = ctx.frame_config;

        // Single-sample scene depth (always created).
        // COPY_SRC is required so TAA can archive scene depth to history.
        let depth_desc = TextureDesc::new(
            fc.width,
            fc.height,
            1,
            1,
            1,
            wgpu::TextureDimension::D2,
            fc.depth_format,
            wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
        );
        let depth_name = if snapshot.outline_mask {
            "Outline_Selected_Depth"
        } else if snapshot.outline_occlusion {
            "Outline_Scene_Depth"
        } else if snapshot.unjittered {
            "Post_TAA_Unjittered_Depth"
        } else {
            "Scene_Depth"
        };
        let scene_depth = ctx.graph.register_texture(depth_name, depth_desc, false);

        let scene_normals = if snapshot.needs_normal {
            let desc = TextureDesc::new_2d(
                fc.width,
                fc.height,
                NORMAL_FORMAT,
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            );
            Some(ctx.graph.register_texture("Scene_Normals", desc, false))
        } else {
            None
        };

        let feature_id = if snapshot.needs_feature_id {
            let desc = TextureDesc::new_2d(
                fc.width,
                fc.height,
                FEATURE_ID_FORMAT,
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            );
            Some(ctx.graph.register_texture("Feature_ID", desc, false))
        } else {
            None
        };

        let velocity_buffer = if snapshot.needs_velocity {
            let desc = TextureDesc::new_2d(
                fc.width,
                fc.height,
                VELOCITY_FORMAT,
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            );
            Some(ctx.graph.register_texture("Velocity_Buffer", desc, false))
        } else {
            None
        };
        let node = PrepassPassNode {
            feature: self,
            snapshot,
            scene_depth,
            scene_normals,
            feature_id,
            velocity_buffer,
            scene_submission,
        };
        let pass_name = if snapshot.outline_mask {
            "Outline_Mask"
        } else if snapshot.outline_occlusion {
            "Outline_Occlusion"
        } else if snapshot.unjittered {
            "Post_TAA_Depth_Prepass"
        } else {
            "Pre_Pass"
        };
        ctx.graph.add_pass(pass_name, |builder| {
            builder.demand_global_state(snapshot.global_state_key);
            builder.demand_scene_submission(scene_submission);
            builder.write_texture(scene_depth);
            if let Some(n) = scene_normals {
                builder.write_texture(n);
            }
            if let Some(f) = feature_id {
                builder.write_texture(f);
            }
            if let Some(v) = velocity_buffer {
                builder.write_texture(v);
            }
            (node, ())
        });

        PrepassOutputs {
            scene_depth,
            scene_normals,
            feature_id,
            velocity_buffer,
        }
    }
}

// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// PassNode (ephemeral per-frame)
// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

/// Ephemeral per-frame prepass node.
///
/// Carries a lightweight snapshot and RDG IDs. A live node gathers exact
/// recipes, the scene coordinator resolves them, and `finalize_prepare`
/// publishes the accepted pipeline IDs before immutable submission executes.
pub struct PrepassPassNode<'a> {
    feature: &'a mut PrepassFeature,
    snapshot: PrepassSnapshot,

    // ─── RDG Resource Slots (filled in setup) ──────────────────────
    scene_depth: TextureNodeId,
    scene_normals: Option<TextureNodeId>,
    feature_id: Option<TextureNodeId>,
    velocity_buffer: Option<TextureNodeId>,

    scene_submission: SceneSubmissionPlanId,
}

impl<'a> PassNode<'a> for PrepassPassNode<'a> {
    fn prepare(&mut self, ctx: &mut PrepareContext<'a>) {
        self.feature
            .gather_submission(ctx, self.snapshot, self.scene_submission);
    }

    fn finalize_prepare(&mut self, ctx: &mut PrepareContext<'a>) {
        ctx.scene_draws
            .publish_prepass_pipeline_l1(&mut self.feature.local_cache);
    }

    fn execute(&self, ctx: &ExecuteContext, encoder: &mut wgpu::CommandEncoder) {
        let gpu_global_bind_group = ctx.global_bind_group.expect(
            "Pre_Pass scene Global Group 0 is missing; its demand was not declared or finalized",
        );

        let mut color_attachments: smallvec::SmallVec<
            [Option<wgpu::RenderPassColorAttachment>; 3],
        > = smallvec::SmallVec::with_capacity(3);

        let normal_clear = wgpu::Color {
            r: 0.5,
            g: 0.5,
            b: 1.0,
            a: 0.0,
        };
        if let Some(scene_normals) = self.scene_normals
            && let Some(att) =
                ctx.get_color_attachment(scene_normals, RenderTargetOps::Clear(normal_clear), None)
        {
            color_attachments.push(Some(att));
        }
        if let Some(feature_id) = self.feature_id
            && let Some(att) = ctx.get_color_attachment(
                feature_id,
                RenderTargetOps::Clear(wgpu::Color::TRANSPARENT),
                None,
            )
        {
            color_attachments.push(Some(att));
        }
        if let Some(velocity_buffer) = self.velocity_buffer
            && let Some(att) = ctx.get_color_attachment(
                velocity_buffer,
                RenderTargetOps::Clear(wgpu::Color::TRANSPARENT),
                None,
            )
        {
            color_attachments.push(Some(att));
        }

        let dtt = ctx.get_depth_stencil_attachment(self.scene_depth, 0.0);

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Depth-Normal-Velocity Prepass"),
            color_attachments: &color_attachments,
            depth_stencil_attachment: dtt,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });

        pass.set_bind_group(0, gpu_global_bind_group, &[]);

        if !self.snapshot.unjittered
            && !self.snapshot.outline_mask
            && !self.snapshot.outline_occlusion
        {
            submit_native_depth_submission(
                &mut pass,
                ctx.scene_submissions,
                self.scene_submission,
                ctx.pipeline_cache,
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

struct DeferredDepthFill {
    depth: TextureNodeId,
    scene_submission: SceneSubmissionPlanId,
}
impl PassNode<'_> for DeferredDepthFill {
    fn execute(&self, ctx: &ExecuteContext, encoder: &mut wgpu::CommandEncoder) {
        if !ctx.scene_submissions.has_fallback_opaque_depth() {
            return;
        }
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Unconfirmed opaque replacement native depth"),
            color_attachments: &[],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: ctx.get_texture_view(self.depth),
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Load,
                    store: wgpu::StoreOp::Store,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_bind_group(
            0,
            ctx.global_bind_group
                .expect("deferred native depth global state"),
            &[],
        );
        submit_fallback_depth_submission(
            &mut pass,
            ctx.scene_submissions,
            self.scene_submission,
            ctx.pipeline_cache,
        );
    }
}

#[cfg(test)]
#[path = "normal_precision_tests.rs"]
mod normal_precision_tests;
