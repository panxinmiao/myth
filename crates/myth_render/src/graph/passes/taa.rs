//! TAA Feature + logical cross-frame history.
//!
//! Graph construction captures a small [`TaaSnapshot`] and declares two-bank
//! color/depth history through [`HistoryRegistry`]. Physical history textures,
//! the pipeline, the parameter upload, and the bind group are all materialized
//! only after the resolve node survives DPE. The next bank is published only
//! after successful queue submission.

use super::taa_stability::StaticSceneEvidence;
use rustc_hash::FxHashMap;
use std::sync::Arc;

use crate::HDR_TEXTURE_FORMAT;
use crate::core::binding::PreparedBindGroupId;
use crate::core::gpu::binding_layout::{depth_texture_2d, sampler, texture_2d, uniform_buffer};
use crate::core::gpu::{CommonSampler, Tracked};
use crate::graph::composer::GraphBuilderContext;
use crate::graph::core::persistent::TEMPORAL_DOMAIN_TTL_FRAMES;
use crate::graph::core::{
    BufferDesc, BufferNodeId, ExecuteContext, HistoryPlan, HistoryRegistry, HistorySetId,
    HistoryTextureRef, PassNode, PrepareContext, RenderTargetOps, TemporalDomainKey, TextureDesc,
    TextureNodeId,
};
use crate::pipeline::{
    ColorTargetKey, FullscreenPipelineKey, RenderPipelineId, ShaderCompilationOptions, ShaderSource,
};
use myth_scene::camera::RenderCamera;

#[derive(Clone)]
pub struct TaaSnapshot {
    params: [f32; 40],
    history: HistoryPlan<2>,
    extent: wgpu::Extent3d,
    copy_output: bool,
    static_evidence: Option<Arc<StaticSceneEvidence>>,
}

impl TaaSnapshot {
    pub(crate) fn with_static_evidence(
        mut self,
        evidence: Option<Arc<StaticSceneEvidence>>,
    ) -> Self {
        self.static_evidence = evidence;
        self
    }
    /// SSR merge and TAA are adjacent. Only this explicit producer/consumer
    /// contract permits interpreting HDR alpha as reflection reactivity.
    pub(crate) fn with_ssr_reactivity(mut self, enabled: bool) -> Self {
        self.params[3] = (((self.params[3] as u32) & !2) | (u32::from(enabled) << 1)) as f32;
        self
    }

    /// CAS reads history and writes a fresh texture, providing isolation itself.
    /// All other callers retain the safe copied output by default.
    pub(crate) fn with_cas_output(mut self, cas_enabled: bool) -> Self {
        self.copy_output = !cas_enabled;
        self
    }

    /// Capture the same committed camera history used to generate motion.
    /// Matrices are kept local to TAA; color history remains linear HDR.
    pub(crate) fn with_camera_history(
        mut self,
        camera: &RenderCamera,
        previous_view_projection: glam::Mat4,
        previous_jitter: glam::Vec2,
        reproject_sky: bool,
    ) -> Self {
        self.params[3] = (((self.params[3] as u32) & !1) | u32::from(reproject_sky)) as f32;
        self.params[4..8].copy_from_slice(&[
            camera.jitter.x,
            camera.jitter.y,
            previous_jitter.x,
            previous_jitter.y,
        ]);
        self.params[8..24].copy_from_slice(&previous_view_projection.inverse().to_cols_array());
        let inverse = (camera.unjittered_projection * camera.view_matrix).inverse();
        // Turn homogeneous world positions into directions before projecting
        // them into the previous camera: camera translation must not move sky.
        let position = glam::Vec3::from(camera.position);
        let direction = |column: glam::Vec4| (column.truncate() - position * column.w).extend(0.0);
        let rays = glam::Mat4::from_cols(
            direction(inverse.x_axis),
            direction(inverse.y_axis),
            direction(inverse.z_axis),
            direction(inverse.w_axis),
        );
        // Orthographic projection preserves direction.w = 0. The resolve
        // deliberately keeps current world-sky color in that case; screen-space
        // planar and solid backgrounds can still accumulate without this path.
        self.params[24..40].copy_from_slice(&(previous_view_projection * rays).to_cols_array());
        self
    }

    /// Previous-frame color history for temporal consumers that execute before
    /// TAA in the current frame. Consumers must account for the resolved grid.
    #[must_use]
    pub fn previous_color(&self) -> Option<HistoryTextureRef> {
        self.history.valid.then_some(self.history.previous[0])
    }
}

#[derive(Default)]
struct TaaPipelineResources {
    pipeline_id: Option<RenderPipelineId>,
    layout: Option<Tracked<wgpu::BindGroupLayout>>,
    static_evidence: Option<Arc<StaticSceneEvidence>>,
}

#[derive(Debug, Clone, Copy)]
struct TaaHistoryDomain {
    set_id: HistorySetId,
    last_planned_frame: u64,
    // The registry swaps these same banks only when both TAA outputs are submitted.
    accumulation: [TaaAccumulation; 2],
}

#[derive(Debug, Default, Clone, Copy)]
struct TaaAccumulation {
    last_temporal_serial: u64,
    last_view_projection: glam::Mat4,
    last_actual_motion_serial: u64,
    motion_recovery: bool,
    last_scene_signature: Option<u64>,
    static_frames: u32,
}

/// Long-lived TAA feature. Static pipeline state remains Feature-owned while
/// dynamic cross-frame textures live in the renderer's HistoryRegistry.
pub struct TaaFeature {
    pipeline: TaaPipelineResources,
    histories: FxHashMap<TemporalDomainKey, TaaHistoryDomain>,
}

impl Default for TaaFeature {
    fn default() -> Self {
        Self::new()
    }
}

impl TaaFeature {
    #[must_use]
    pub fn new() -> Self {
        Self {
            pipeline: TaaPipelineResources::default(),
            histories: FxHashMap::default(),
        }
    }

    /// Capture POD parameters and plan logical history banks. No WGPU object is
    /// created and no GPU upload occurs here.
    #[allow(clippy::too_many_arguments)]
    pub fn extract(
        &mut self,
        histories: &mut HistoryRegistry,
        scene_id: u32,
        camera: &RenderCamera,
        feedback_weight: f32,
        temporal_serial: u64,
        renderer_frame: u64,
        size: (u32, u32),
        depth_format: wgpu::TextureFormat,
    ) -> TaaSnapshot {
        self.extract_with_static_scene(
            histories,
            scene_id,
            camera,
            feedback_weight,
            temporal_serial,
            renderer_frame,
            size,
            depth_format,
            None,
        )
    }

    /// `scene_signature` is supplied only for trusted, CPU-versioned static
    /// producers. Other consumers retain the ordinary visibility-tested TAA.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn extract_with_static_scene(
        &mut self,
        histories: &mut HistoryRegistry,
        scene_id: u32,
        camera: &RenderCamera,
        feedback_weight: f32,
        temporal_serial: u64,
        renderer_frame: u64,
        size: (u32, u32),
        depth_format: wgpu::TextureFormat,
        scene_signature: Option<u64>,
    ) -> TaaSnapshot {
        let key = TemporalDomainKey::new(scene_id, camera.camera_id);
        let view_projection = camera.unjittered_projection * camera.view_matrix;
        if self.histories.get(&key).is_some_and(|domain| {
            renderer_frame.saturating_sub(domain.last_planned_frame) > TEMPORAL_DOMAIN_TTL_FRAMES
        }) {
            let expired = self
                .histories
                .remove(&key)
                .expect("expired TAA history domain must exist");
            let removed = histories.remove_set(expired.set_id);
            debug_assert!(removed, "TAA history domain lost its registry set");
        }
        let set_id = if let Some(domain) = self.histories.get_mut(&key) {
            domain.last_planned_frame = renderer_frame;
            domain.set_id
        } else {
            let id = histories.create_set();
            self.histories.insert(
                key,
                TaaHistoryDomain {
                    set_id: id,
                    last_planned_frame: renderer_frame,
                    accumulation: [TaaAccumulation::default(); 2],
                },
            );
            id
        };

        let extent = wgpu::Extent3d {
            width: size.0.max(1),
            height: size.1.max(1),
            depth_or_array_layers: 1,
        };
        let color_desc = TextureDesc::new_2d(
            extent.width,
            extent.height,
            HDR_TEXTURE_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
        );
        let depth_desc = TextureDesc::new_2d(
            extent.width,
            extent.height,
            depth_format,
            wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        );
        let camera_cut = camera.camera_cut != 0;
        let history = histories.plan_set(
            set_id,
            [color_desc, depth_desc],
            temporal_serial,
            camera_cut,
        );
        let reject_history = camera_cut || !history.valid;
        let banks = &mut self
            .histories
            .get_mut(&key)
            .expect("planned TAA history domain must exist")
            .accumulation;
        let write_bank = usize::from(history.commit.write_bank);
        let mut domain = if reject_history {
            TaaAccumulation {
                last_temporal_serial: temporal_serial,
                last_view_projection: view_projection,
                ..Default::default()
            }
        } else {
            banks[1 - write_bank]
        };
        let new_serial = domain.last_temporal_serial != temporal_serial;
        let unchanged = scene_signature.is_some()
            && scene_signature == domain.last_scene_signature
            && view_projection == domain.last_view_projection
            && temporal_serial > domain.last_temporal_serial;
        if reject_history
            || scene_signature.is_none()
            || scene_signature != domain.last_scene_signature
            || view_projection != domain.last_view_projection
        {
            domain.static_frames = 0;
        } else if new_serial {
            domain.static_frames = if unchanged {
                domain.static_frames.saturating_add(1).min(264)
            } else {
                0
            };
        }
        domain.last_scene_signature = scene_signature;
        if new_serial {
            if temporal_serial < domain.last_temporal_serial {
                domain.last_actual_motion_serial = 0;
                domain.motion_recovery = false;
            } else if !view_projection.abs_diff_eq(domain.last_view_projection, 1e-5) {
                domain.last_actual_motion_serial = temporal_serial;
                domain.motion_recovery = false;
            } else {
                let since_motion = temporal_serial.saturating_sub(domain.last_actual_motion_serial);
                domain.motion_recovery =
                    domain.last_actual_motion_serial != 0 && (1..=8).contains(&since_motion);
            }
            domain.last_temporal_serial = temporal_serial;
            domain.last_view_projection = view_projection;
        }
        banks[write_bank] = domain;

        let mut params = [0.0; 40];
        // Eight ordinary frames clear motion history before progressive
        // stationary accumulation begins. A bounded count keeps responsiveness
        // and leaves enough precision for half-float HDR history updates.
        let static_scene = !reject_history
            && domain.static_frames > 8
            && !domain.motion_recovery
            && feedback_weight > 0.0;
        if static_scene && domain.static_frames == 9 {
            log::debug!(
                "TAA static coverage accumulation eligible: scene={scene_id}, serial={temporal_serial}"
            );
        }
        let static_weight = if static_scene {
            feedback_weight
                .max(1.0 - 1.0 / (domain.static_frames - 7) as f32)
                .min(255.0 / 256.0)
        } else {
            0.0
        };
        params[..4].copy_from_slice(&[
            feedback_weight,
            static_weight,
            f32::from(reject_history),
            ((u32::from(domain.motion_recovery) << 2) | (u32::from(static_scene) << 3)) as f32,
        ]);
        TaaSnapshot {
            params,
            history,
            extent,
            copy_output: true,
            static_evidence: None,
        }
        .with_camera_history(camera, view_projection, camera.jitter, false)
    }

    /// Retire history for scene/camera domains that have not planned a TAA
    /// frame within `ttl` renderer frames.
    pub(crate) fn garbage_collect(
        &mut self,
        histories: &mut HistoryRegistry,
        current_frame: u64,
        ttl: u64,
    ) -> usize {
        let before = self.histories.len();
        self.histories.retain(|_, domain| {
            let live = current_frame.saturating_sub(domain.last_planned_frame) <= ttl;
            if !live {
                let removed = histories.remove_set(domain.set_id);
                debug_assert!(removed, "TAA history domain lost its registry set");
            }
            live
        });
        before - self.histories.len()
    }

    /// Resolve into the next persistent color bank, then isolate its clean
    /// result with a transient copy (or the following CAS output). The same
    /// node archives scene depth, so later in-place transparent/composite
    /// passes cannot pollute history and color/depth publish atomically.
    pub fn add_to_graph<'a>(
        &'a mut self,
        ctx: &mut GraphBuilderContext<'a, '_>,
        snapshot: TaaSnapshot,
        active_color: TextureNodeId,
        velocity: TextureNodeId,
        scene_depth: TextureNodeId,
    ) -> TextureNodeId {
        let history_color = ctx
            .graph
            .import_persistent_texture("TAA_History_Color_Previous", snapshot.history.previous[0]);
        let history_depth = ctx
            .graph
            .import_persistent_texture("TAA_History_Depth_Previous", snapshot.history.previous[1]);
        let next_color = ctx
            .graph
            .import_persistent_texture("TAA_History_Color_Next", snapshot.history.next[0]);
        let next_depth = ctx
            .graph
            .import_persistent_texture("TAA_History_Depth_Next", snapshot.history.next[1]);

        self.pipeline.static_evidence = snapshot.static_evidence.clone();
        let pipeline = &mut self.pipeline;
        let resolved_color = ctx.graph.add_pass("TAA_Resolve", |builder| {
            builder.read_texture(active_color);
            builder.read_texture(history_color);
            builder.read_texture(velocity);
            builder.read_texture(scene_depth);
            builder.read_texture(history_depth);
            builder.write_texture(next_color);
            builder.write_texture(next_depth);
            let resolved_color = snapshot.copy_output.then(|| {
                builder.create_texture(
                    "TAA_Resolved",
                    TextureDesc::new_2d(
                        snapshot.extent.width,
                        snapshot.extent.height,
                        HDR_TEXTURE_FORMAT,
                        wgpu::TextureUsages::RENDER_ATTACHMENT
                            | wgpu::TextureUsages::TEXTURE_BINDING
                            | wgpu::TextureUsages::COPY_SRC
                            | wgpu::TextureUsages::COPY_DST,
                    ),
                )
            });
            let params_buffer = builder.create_buffer(
                "TAA_Params",
                BufferDesc::new(
                    160,
                    wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                ),
            );

            let node = TaaPassNode {
                resources: pipeline,
                params: snapshot.params,
                current_color: active_color,
                history_color,
                velocity,
                scene_depth,
                history_depth,
                resolved_color,
                output_color_history: next_color,
                output_depth: next_depth,
                params_buffer,
                extent: snapshot.extent,
                pipeline_id: None,
                bind_group: None,
            };
            (node, resolved_color.unwrap_or(next_color))
        });
        ctx.graph
            .register_history_commit(snapshot.history.commit, &[next_color, next_depth]);
        resolved_color
    }
}

impl TaaPipelineResources {
    fn ensure_resources(&mut self, ctx: &mut PrepareContext<'_>) {
        if self.pipeline_id.is_some() && self.layout.is_some() {
            return;
        }

        let (shader, shader_hash) = ctx.shader_manager.get_or_compile(
            ctx.device,
            ShaderSource::File("entry/post_process/taa_resolve"),
            &ShaderCompilationOptions::default(),
        );
        let target = ColorTargetKey::from(wgpu::ColorTargetState {
            format: HDR_TEXTURE_FORMAT,
            blend: Some(wgpu::BlendState::REPLACE),
            write_mask: wgpu::ColorWrites::ALL,
        });
        let key = FullscreenPipelineKey::fullscreen(shader_hash, smallvec::smallvec![target], None);

        if let Some(id) = ctx.pipeline_cache.get_fullscreen_pipeline_id(&key) {
            self.pipeline_id = Some(id);
            self.layout = Some(ctx.pipeline_cache.get_tracked_layout(id, 0).clone());
            return;
        }

        let layout = create_layout(ctx.device);
        let pipeline_layout = ctx
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: Some("TAA Pipeline Layout"),
                bind_group_layouts: &[Some(&layout)],
                immediate_size: 0,
            });
        let id = ctx.pipeline_cache.get_or_create_fullscreen(
            ctx.device,
            shader,
            &pipeline_layout,
            &key,
            "TAA Resolve Pipeline",
        );
        ctx.pipeline_cache
            .register_render_layouts(id, smallvec::smallvec![layout.clone()]);
        self.pipeline_id = Some(id);
        self.layout = Some(layout);
    }

    fn pipeline_id(&self) -> RenderPipelineId {
        self.pipeline_id
            .expect("TAA pipeline must be prepared by the live resolve node")
    }

    fn layout(&self) -> &Tracked<wgpu::BindGroupLayout> {
        self.layout
            .as_ref()
            .expect("TAA layout must be prepared by the live resolve node")
    }
}

fn create_layout(device: &wgpu::Device) -> Tracked<wgpu::BindGroupLayout> {
    Tracked::new(
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("TAA BindGroup Layout"),
            entries: &[
                texture_2d(
                    0,
                    wgpu::ShaderStages::FRAGMENT,
                    wgpu::TextureSampleType::Float { filterable: true },
                ),
                texture_2d(
                    1,
                    wgpu::ShaderStages::FRAGMENT,
                    wgpu::TextureSampleType::Float { filterable: true },
                ),
                texture_2d(
                    2,
                    wgpu::ShaderStages::FRAGMENT,
                    wgpu::TextureSampleType::Float { filterable: false },
                ),
                depth_texture_2d(3, wgpu::ShaderStages::FRAGMENT),
                depth_texture_2d(4, wgpu::ShaderStages::FRAGMENT),
                sampler(
                    5,
                    wgpu::ShaderStages::FRAGMENT,
                    wgpu::SamplerBindingType::Filtering,
                ),
                sampler(
                    6,
                    wgpu::ShaderStages::FRAGMENT,
                    wgpu::SamplerBindingType::NonFiltering,
                ),
                uniform_buffer(7, wgpu::ShaderStages::FRAGMENT),
            ],
        }),
    )
}

struct TaaPassNode<'a> {
    resources: &'a mut TaaPipelineResources,
    params: [f32; 40],
    current_color: TextureNodeId,
    history_color: TextureNodeId,
    velocity: TextureNodeId,
    scene_depth: TextureNodeId,
    history_depth: TextureNodeId,
    resolved_color: Option<TextureNodeId>,
    output_color_history: TextureNodeId,
    output_depth: TextureNodeId,
    params_buffer: BufferNodeId,
    extent: wgpu::Extent3d,
    pipeline_id: Option<RenderPipelineId>,
    bind_group: Option<PreparedBindGroupId>,
}

impl<'a> PassNode<'a> for TaaPassNode<'a> {
    fn prepare(&mut self, ctx: &mut PrepareContext<'a>) {
        self.resources.ensure_resources(ctx);
        self.pipeline_id = Some(self.resources.pipeline_id());
        if self.params[3] as u32 & 8 != 0
            && self
                .resources
                .static_evidence
                .as_ref()
                .is_none_or(|evidence| !evidence.assets_still_match(ctx.assets))
        {
            log::debug!("TAA static accumulation disabled by prepare-time asset revalidation");
            self.params[3] = ((self.params[3] as u32) & !8) as f32;
        }
        ctx.write_buffer(self.params_buffer, 0, bytemuck::cast_slice(&self.params));
        self.bind_group = Some(
            crate::myth_bind_group!(ctx, self.resources.layout(), Some("TAA BindGroup"), [
                0 => self.current_color,
                1 => self.history_color,
                2 => self.velocity,
                3 => self.scene_depth,
                4 => self.history_depth,
                5 => CommonSampler::LinearClamp,
                6 => CommonSampler::NearestClamp,
                7 => self.params_buffer,
            ]),
        );
    }

    fn execute(&self, ctx: &ExecuteContext, encoder: &mut wgpu::CommandEncoder) {
        let target =
            ctx.get_color_attachment(self.output_color_history, RenderTargetOps::DontCare, None);
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("TAA Resolve Pass"),
                color_attachments: &[target],
                depth_stencil_attachment: None,
                ..Default::default()
            });
            pass.set_pipeline(
                ctx.pipeline_cache
                    .get_render_pipeline(self.pipeline_id.expect("TAA pipeline not prepared")),
            );
            pass.set_bind_group(
                0,
                ctx.resolve_prepared_bind_group(
                    self.bind_group.expect("TAA bind group not prepared"),
                ),
                &[],
            );
            pass.draw(0..3, 0..1);
        }

        if let Some(resolved_color) = self.resolved_color {
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: ctx.get_texture(self.output_color_history),
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: ctx.get_texture(resolved_color),
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                self.extent,
            );
        }
        encoder.copy_texture_to_texture(
            wgpu::TexelCopyTextureInfo {
                texture: ctx.get_texture(self.scene_depth),
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            wgpu::TexelCopyTextureInfo {
                texture: ctx.get_texture(self.output_depth),
                mip_level: 0,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            self.extent,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use myth_scene::camera::Camera;

    const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;

    #[test]
    fn proven_static_accumulation_stops_on_scene_or_camera_change_and_retries_do_not_age_it() {
        let mut registry = HistoryRegistry::new();
        let mut feature = TaaFeature::new();
        let mut camera = render_camera(91);
        let run = |feature: &mut TaaFeature,
                   registry: &mut HistoryRegistry,
                   camera: &RenderCamera,
                   serial,
                   signature| {
            feature.extract_with_static_scene(
                registry,
                3,
                camera,
                0.95,
                serial,
                serial,
                (128, 64),
                DEPTH_FORMAT,
                signature,
            )
        };
        let mut last_weight = 0.0;
        for serial in 1..=40 {
            let snapshot = run(&mut feature, &mut registry, &camera, serial, Some(11));
            if serial >= 12 {
                assert_ne!(snapshot.params[3] as u32 & 8, 0);
                assert!(snapshot.params[1] >= last_weight);
                last_weight = snapshot.params[1];
            }
            commit(&mut registry, &snapshot);
        }
        let retry = run(&mut feature, &mut registry, &camera, 40, Some(11));
        assert_eq!(retry.params[1], last_weight);
        // A failed attempt at the next serial cannot reset the committed camera
        // or scene evidence used by a retry of this same temporal sample.
        let mut abandoned_camera = camera.clone();
        abandoned_camera.view_matrix = glam::Mat4::from_translation(glam::Vec3::X);
        let abandoned = run(&mut feature, &mut registry, &abandoned_camera, 41, Some(99));
        assert_eq!(abandoned.params[3] as u32 & 8, 0);
        let retried = run(&mut feature, &mut registry, &camera, 41, Some(11));
        assert_ne!(retried.params[3] as u32 & 8, 0);
        assert!(retried.params[1] >= last_weight);
        let changed = run(&mut feature, &mut registry, &camera, 41, Some(12));
        assert_eq!(changed.params[3] as u32 & 8, 0);
        commit(&mut registry, &changed);
        for serial in 42..=60 {
            let snapshot = run(&mut feature, &mut registry, &camera, serial, Some(12));
            commit(&mut registry, &snapshot);
        }
        camera.view_matrix = glam::Mat4::from_translation(glam::Vec3::new(0.01, 0.0, 0.0));
        let moved = run(&mut feature, &mut registry, &camera, 61, Some(12));
        assert_eq!(moved.params[3] as u32 & 8, 0);
        commit(&mut registry, &moved);
        for serial in 62..=80 {
            let snapshot = run(&mut feature, &mut registry, &camera, serial, None);
            assert_eq!(snapshot.params[3] as u32 & 8, 0);
            commit(&mut registry, &snapshot);
        }
    }

    fn render_camera(camera_id: u128) -> RenderCamera {
        let mut camera = Camera::new_perspective(45.0, 1.0, 0.1);
        let mut render_camera = camera.extract_render_camera();
        render_camera.camera_id = camera_id;
        render_camera.camera_cut = 0;
        render_camera
    }

    fn extract(
        feature: &mut TaaFeature,
        registry: &mut HistoryRegistry,
        scene_id: u32,
        camera: &RenderCamera,
        temporal_serial: u64,
        renderer_frame: u64,
    ) -> TaaSnapshot {
        feature.extract(
            registry,
            scene_id,
            camera,
            0.9,
            temporal_serial,
            renderer_frame,
            (128, 64),
            DEPTH_FORMAT,
        )
    }

    fn commit(registry: &mut HistoryRegistry, snapshot: &TaaSnapshot) {
        assert!(registry.commit(
            snapshot.history.commit,
            &snapshot.history.next.map(|texture| texture.id),
        ));
    }

    #[test]
    fn taa_domain_keying_keeps_committed_histories_independent() {
        let mut registry = HistoryRegistry::new();
        let mut feature = TaaFeature::new();
        let camera_a = render_camera(21);
        let camera_b = render_camera(22);

        let a1 = extract(&mut feature, &mut registry, 1, &camera_a, 1, 1);
        let b1 = extract(&mut feature, &mut registry, 1, &camera_b, 1, 1);
        let other_scene = extract(&mut feature, &mut registry, 2, &camera_a, 1, 1);
        assert!(a1.previous_color().is_none());
        assert_eq!(a1.params[2].to_bits(), 1.0_f32.to_bits());
        assert_ne!(a1.history.next[0].id, b1.history.next[0].id);
        assert_ne!(a1.history.next[0].id, other_scene.history.next[0].id);

        commit(&mut registry, &a1);
        commit(&mut registry, &b1);
        let a2 = extract(&mut feature, &mut registry, 1, &camera_a, 2, 2);
        let b2 = extract(&mut feature, &mut registry, 1, &camera_b, 2, 2);

        assert!(a2.history.valid);
        assert!(b2.history.valid);
        assert_eq!(a2.previous_color(), Some(a1.history.next[0]));
        assert_eq!(b2.previous_color(), Some(b1.history.next[0]));
        assert_eq!(a2.params[2].to_bits(), 0.0_f32.to_bits());
    }

    #[test]
    fn taa_cut_and_idle_reentry_reset_the_existing_domain_atomically() {
        let mut registry = HistoryRegistry::new();
        let mut feature = TaaFeature::new();
        let mut camera = render_camera(31);

        let first = extract(&mut feature, &mut registry, 1, &camera, 1, 1);
        commit(&mut registry, &first);
        let warm = extract(&mut feature, &mut registry, 1, &camera, 2, 2);
        assert!(warm.history.valid);

        camera.camera_cut = 1;
        let cut = extract(&mut feature, &mut registry, 1, &camera, 3, 3);
        assert!(!cut.history.valid);
        assert_eq!(cut.params[2].to_bits(), 1.0_f32.to_bits());
        assert_eq!(cut.history.commit.set_id, first.history.commit.set_id);
        assert!(!registry.commit(
            warm.history.commit,
            &warm.history.next.map(|texture| texture.id),
        ));
        commit(&mut registry, &cut);

        camera.camera_cut = 0;
        let expired = extract(
            &mut feature,
            &mut registry,
            1,
            &camera,
            4,
            TEMPORAL_DOMAIN_TTL_FRAMES + 4,
        );
        assert!(!expired.history.valid);
        assert_ne!(expired.history.commit.set_id, cut.history.commit.set_id);
    }

    fn camera_history_snapshot(
        camera: &RenderCamera,
        previous_view_projection: glam::Mat4,
    ) -> TaaSnapshot {
        extract(
            &mut TaaFeature::new(),
            &mut HistoryRegistry::new(),
            1,
            camera,
            1,
            1,
        )
        .with_camera_history(
            camera,
            previous_view_projection,
            glam::Vec2::new(-0.02, 0.03),
            true,
        )
    }

    fn matrix_from_params(params: &[f32]) -> glam::Mat4 {
        glam::Mat4::from_cols_array(params.try_into().expect("one 4x4 matrix"))
    }

    #[expect(
        clippy::float_cmp,
        reason = "Authored flags and copied uniform values must remain exactly equal; reconstructed geometry retains its tolerance."
    )]
    #[test]
    fn taa_camera_history_params_preserve_layout_and_previous_projection() {
        use glam::{Mat4, Quat, Vec2, Vec3};

        let mut camera = render_camera(41);
        camera.jitter = Vec2::new(0.01, -0.04);
        let previous_view =
            Mat4::from_rotation_translation(Quat::from_rotation_y(0.25), Vec3::new(3.0, 2.0, 4.0))
                .inverse();
        for projection in [
            Mat4::perspective_infinite_reverse_rh(0.9, 1.5, 0.2),
            Mat4::orthographic_rh(-4.0, 4.0, -3.0, 3.0, 100.0, 0.2),
        ] {
            let previous_vp = projection * previous_view;
            let snapshot = camera_history_snapshot(&camera, previous_vp);
            assert_eq!(std::mem::size_of_val(&snapshot.params), 160);
            assert_eq!(&snapshot.params[4..8], &[0.01, -0.04, -0.02, 0.03]);
            assert_eq!(snapshot.params[3], 1.0);
            let reactive = snapshot.clone().with_ssr_reactivity(true);
            assert_eq!(reactive.params[3], 3.0);
            assert_eq!(reactive.with_ssr_reactivity(false).params, snapshot.params);
            let inverse = matrix_from_params(&snapshot.params[8..24]);
            // Recover a previous-frame surface point after camera translation,
            // for both infinite perspective and finite orthographic reverse Z.
            let world = previous_view.inverse() * Vec3::new(0.7, -0.4, -7.0).extend(1.0);
            let clip = previous_vp * world;
            let reconstructed = inverse * (clip / clip.w);
            assert!((reconstructed / reconstructed.w).abs_diff_eq(world, 2e-4));
        }
    }

    #[test]
    fn taa_sky_history_ignores_current_and_previous_camera_translation() {
        use glam::{Mat4, Quat, Vec3};

        let mut camera = render_camera(42);
        let current_rotation = Quat::from_rotation_y(0.2);
        let previous_rotation = Quat::from_rotation_y(-0.1);
        camera.view_matrix = Mat4::from_quat(current_rotation).inverse();
        camera.position = Vec3::ZERO.into();
        let previous_vp =
            camera.unjittered_projection * Mat4::from_quat(previous_rotation).inverse();
        let reference = camera_history_snapshot(&camera, previous_vp);

        let current_position = Vec3::new(12.0, -4.0, 7.0);
        camera.view_matrix =
            Mat4::from_rotation_translation(current_rotation, current_position).inverse();
        camera.position = current_position.into();
        let previous_view =
            Mat4::from_rotation_translation(previous_rotation, Vec3::new(-3.0, 6.0, 11.0))
                .inverse();
        let translated =
            camera_history_snapshot(&camera, camera.unjittered_projection * previous_view);
        let reference_sky = matrix_from_params(&reference.params[24..40]);
        let translated_sky = matrix_from_params(&translated.params[24..40]);
        for ndc in [glam::Vec2::ZERO, glam::Vec2::new(0.4, -0.3)] {
            let clip = ndc.extend(1.0).extend(1.0);
            let reference = reference_sky * clip;
            let translated = translated_sky * clip;
            assert!((reference / reference.w).abs_diff_eq(translated / translated.w, 2e-4));
        }
    }

    #[test]
    fn taa_sky_history_tracks_rotation_and_projection_changes() {
        use glam::{Mat4, Quat, Vec3};

        let mut camera = render_camera(43);
        let current_rotation = Quat::from_rotation_y(0.25);
        let previous_rotation = Quat::from_rotation_x(-0.1);
        camera.view_matrix = Mat4::from_quat(current_rotation).inverse();
        camera.position = Vec3::ZERO.into();
        let previous_projection = Mat4::perspective_infinite_reverse_rh(1.1, 1.7, 0.3);
        let previous_vp = previous_projection * Mat4::from_quat(previous_rotation).inverse();
        let snapshot = camera_history_snapshot(&camera, previous_vp);
        let sky = matrix_from_params(&snapshot.params[24..40]);
        let current_clip = glam::vec4(0.35, -0.2, 1.0, 1.0);
        let current_ray = camera.unjittered_projection.inverse() * current_clip;
        let world_ray = current_rotation * current_ray.truncate();
        let previous_ray = previous_rotation.inverse() * world_ray;
        let expected = previous_projection * previous_ray.extend(0.0);
        let actual = sky * current_clip;
        assert!((actual / actual.w).abs_diff_eq(expected / expected.w, 2e-5));
        assert!(
            !(actual / actual.w)
                .truncate()
                .abs_diff_eq(current_clip.truncate(), 1e-3)
        );
    }

    #[expect(
        clippy::float_cmp,
        reason = "The orthographic direction and disabled reprojection flag must stay exactly zero."
    )]
    #[test]
    fn taa_orthographic_world_sky_has_no_perspective_history_coordinate() {
        let mut camera = Camera::new_orthographic(4.0, 1.5, 0.1, 100.0).extract_render_camera();
        camera.camera_cut = 0;
        let previous_vp = camera.unjittered_projection * camera.view_matrix;
        let snapshot = camera_history_snapshot(&camera, previous_vp);
        let sky = matrix_from_params(&snapshot.params[24..40]);
        let previous_clip = sky * glam::vec4(0.25, -0.3, 1.0, 1.0);
        // The resolve's previous.w guard intentionally falls back to current
        // world-sky color. Planar/solid backgrounds bypass sky reprojection.
        assert_eq!(previous_clip.w, 0.0);
        let screen_background =
            snapshot.with_camera_history(&camera, previous_vp, glam::Vec2::ZERO, false);
        assert_eq!(screen_background.params[3], 0.0);
    }
}
