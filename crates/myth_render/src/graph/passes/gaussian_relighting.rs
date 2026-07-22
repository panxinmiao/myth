//! Screen-space lighting transfer for Gaussian splatting.
//!
//! Ordinary opaque proxy meshes are lit with Myth's standard physical
//! material path into an isolated linear-HDR target. RGB stores the lighting
//! approximation and alpha stores proxy coverage. The Gaussian composite
//! consumes this map later; no mesh or scene colour is modified here.

use crate::HDR_TEXTURE_FORMAT;
use crate::core::binding::PreparedBindGroupId;
use crate::core::gpu::GlobalStateKey;
use crate::graph::composer::GraphBuilderContext;
use crate::graph::core::scene_submission::{SceneSubmissionKey, SceneSubmissionPlanId};
use crate::graph::core::{
    ClusteredScreenBindings, ExecuteContext, PassNode, PrepareContext, RenderTargetOps,
    TextureDesc, TextureNodeId, build_screen_bind_group,
};
use crate::graph::passes::draw::submit_scene_submission;

/// Adds the optional Gaussian proxy-lighting pass to the render graph.
///
/// Callers must gate this function on an enabled relighting configuration and
/// a non-empty proxy queue. Keeping the gate outside the feature guarantees
/// that the disabled path owns no graph resources or submission plan.
pub(crate) fn add_gaussian_relighting_to_graph(
    ctx: &mut GraphBuilderContext<'_, '_>,
    global_state_key: GlobalStateKey,
    texture_scale: f32,
    shadow_tex: Option<TextureNodeId>,
    shadow_cube_tex: Option<TextureNodeId>,
    pmrem_tex: Option<TextureNodeId>,
    mut scene_lighting: ClusteredScreenBindings,
) -> TextureNodeId {
    // Cluster records index full-resolution screen tiles. A scaled relighting
    // target therefore uses the standard non-clustered light loop while still
    // sharing the scene's canonical light buffers.
    scene_lighting.params = None;
    scene_lighting.records = None;
    scene_lighting.light_indices = None;

    let width = ((ctx.frame_config.width as f32 * texture_scale).round() as u32).max(1);
    let height = ((ctx.frame_config.height as f32 * texture_scale).round() as u32).max(1);
    let color_desc = TextureDesc::new_2d(
        width,
        height,
        HDR_TEXTURE_FORMAT,
        wgpu::TextureUsages::RENDER_ATTACHMENT
            | wgpu::TextureUsages::TEXTURE_BINDING
            | wgpu::TextureUsages::COPY_SRC,
    );
    let depth_desc = TextureDesc::new_2d(
        width,
        height,
        ctx.frame_config.depth_format,
        wgpu::TextureUsages::RENDER_ATTACHMENT,
    );
    let scene_submission = ctx
        .graph
        .reserve_scene_submission(SceneSubmissionKey::RelightingProxy);

    ctx.graph.add_pass("GS_Relighting_Proxy", |builder| {
        builder.demand_global_state(global_state_key);
        builder.demand_scene_submission(scene_submission);
        let lighting = builder.create_texture("GS_Relighting_HDR", color_desc);
        let depth = builder.create_texture("GS_Relighting_Depth", depth_desc);

        if let Some(shadow) = shadow_tex {
            builder.read_texture(shadow);
        }
        if let Some(shadow_cube) = shadow_cube_tex {
            builder.read_texture(shadow_cube);
        }
        if let Some(pmrem) = pmrem_tex {
            builder.read_texture(pmrem);
        }
        if let Some(light_metadata) = scene_lighting.light_metadata {
            builder.read_buffer(light_metadata);
        }
        if let Some(lights) = scene_lighting.lights {
            builder.read_buffer(lights);
        }
        if let Some(transmittance) = scene_lighting.atmosphere_transmittance {
            builder.read_texture(transmittance);
        }
        if let Some(bake_params) = scene_lighting.atmosphere_bake_params {
            builder.read_buffer(bake_params);
        }

        (
            GaussianRelightingPassNode {
                lighting,
                depth,
                shadow_tex,
                shadow_cube_tex,
                scene_lighting,
                scene_submission,
                screen_bind_group: None,
            },
            lighting,
        )
    })
}

struct GaussianRelightingPassNode {
    lighting: TextureNodeId,
    depth: TextureNodeId,
    shadow_tex: Option<TextureNodeId>,
    shadow_cube_tex: Option<TextureNodeId>,
    scene_lighting: ClusteredScreenBindings,
    scene_submission: SceneSubmissionPlanId,
    screen_bind_group: Option<PreparedBindGroupId>,
}

impl<'a> PassNode<'a> for GaussianRelightingPassNode {
    fn prepare(&mut self, ctx: &mut PrepareContext<'a>) {
        self.screen_bind_group = Some(build_screen_bind_group(
            ctx,
            None,
            None,
            self.shadow_tex,
            self.shadow_cube_tex,
            self.scene_lighting,
        ));
    }

    fn execute(&self, ctx: &ExecuteContext, encoder: &mut wgpu::CommandEncoder) {
        let global_bind_group = ctx.global_bind_group.expect(
            "GS_Relighting_Proxy scene Global Group 0 is missing; its demand was not finalized",
        );
        let color = ctx.get_color_attachment(
            self.lighting,
            RenderTargetOps::Clear(wgpu::Color::TRANSPARENT),
            None,
        );
        let depth = ctx.get_depth_stencil_attachment(self.depth, 0.0);
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("Gaussian Relighting Proxy Pass"),
            color_attachments: &[color],
            depth_stencil_attachment: depth,
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });
        pass.set_bind_group(0, global_bind_group, &[]);
        pass.set_bind_group(
            3,
            ctx.resolve_prepared_bind_group(
                self.screen_bind_group
                    .expect("Gaussian relighting screen bind group was not prepared"),
            ),
            &[],
        );
        submit_scene_submission(
            &mut pass,
            ctx.scene_submissions,
            self.scene_submission,
            ctx.pipeline_cache,
        );
    }
}
