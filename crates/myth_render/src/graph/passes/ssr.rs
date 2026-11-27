//! Screen Space Reflections with graph-owned temporal history.
//!
//! SSR is a four-stage Trace → Temporal → Spatial → Merge chain. Graph build
//! captures a lightweight [`SsrSnapshot`], while every stage lazily prepares
//! only its own static GPU state after DPE. Reflection and validation metadata
//! form one logical two-bank history set and are published atomically only
//! after successful queue submission.

use std::mem::size_of;

use rustc_hash::FxHashMap;

use crate::HDR_TEXTURE_FORMAT;
use crate::core::binding::PreparedBindGroupId;
use crate::core::gpu::binding_layout::{sampler, texture, texture_2d, uniform_buffer};
use crate::core::gpu::{CommonSampler, GlobalStateKey, Tracked};
use crate::graph::composer::GraphBuilderContext;
use crate::graph::core::persistent::TEMPORAL_DOMAIN_TTL_FRAMES;
use crate::graph::core::{
    BufferDesc, BufferNodeId, ExecuteContext, HistoryPlan, HistoryRegistry, HistorySetId, PassNode,
    PrepareContext, RenderTargetOps, TemporalDomainKey, TextureDesc, TextureNodeId,
};
use crate::pipeline::{
    ColorTargetKey, FullscreenPipelineKey, RenderPipelineId, ShaderCompilationOptions, ShaderSource,
};
use myth_resources::buffer::CpuBuffer;
use myth_resources::ssr::SsrUniforms;
use myth_resources::uniforms::WgslStruct;
use myth_scene::camera::RenderCamera;

const SSR_TEXTURE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const SSR_HISTORY_FLAG_VALID: u32 = 1 << 0;
const SSR_HISTORY_FLAG_CAMERA_CUT: u32 = 1 << 1;
const SSR_FLAG_TAA_REACTIVE: u32 = 1 << 2;
const SSR_RUNTIME_HISTORY_MASK: u32 =
    SSR_HISTORY_FLAG_VALID | SSR_HISTORY_FLAG_CAMERA_CUT | SSR_FLAG_TAA_REACTIVE;

fn ssr_trace_resolution(width: u32, height: u32, half_resolution: bool) -> (u32, u32) {
    if half_resolution {
        (width.div_ceil(2).max(1), height.div_ceil(2).max(1))
    } else {
        (width.max(1), height.max(1))
    }
}

fn blue_noise_view_dimension() -> wgpu::TextureViewDimension {
    if cfg!(feature = "advanced_noise") {
        wgpu::TextureViewDimension::D2Array
    } else {
        wgpu::TextureViewDimension::D2
    }
}

#[must_use = "SSA Graph: consume the merged color output from SSR"]
pub struct SsrOutputs {
    pub merged_color: TextureNodeId,
    #[cfg(feature = "debug_view")]
    pub raw_reflection: TextureNodeId,
    #[cfg(feature = "debug_view")]
    pub clean_reflection: TextureNodeId,
    #[cfg(feature = "debug_view")]
    pub raw_diagnostic: Option<TextureNodeId>,
}

/// Per-frame CPU-only data captured while Composer builds the graph.
#[derive(Clone, Copy)]
pub struct SsrSnapshot {
    uniforms: SsrUniforms,
    history: HistoryPlan<3>,
    trace_resolution: (u32, u32),
    max_steps: u32,
    trace_diagnostics: bool,
    global_state_key: GlobalStateKey,
}

impl SsrSnapshot {
    /// The immediately following TAA resolve consumes temporary HDR alpha as
    /// reflection reactivity and restores opaque alpha on every output path.
    pub(crate) fn with_taa_reactivity(mut self, enabled: bool) -> Self {
        self.uniforms.frame_params.w &= !SSR_FLAG_TAA_REACTIVE;
        if enabled {
            self.uniforms.frame_params.w |= SSR_FLAG_TAA_REACTIVE;
        }
        self
    }

    pub(crate) fn with_camera_history(mut self, previous_view_projection: glam::Mat4) -> Self {
        self.uniforms.previous_view_projection_inverse = previous_view_projection.inverse();
        self
    }
}

/// Long-lived SSR owner. Static resources are physically partitioned by stage
/// so a debug root can keep only a prefix live without preparing the suffix.
pub struct SsrFeature {
    raw: SsrRawFeature,
    temporal: SsrTemporalFeature,
    spatial: SsrSpatialFeature,
    merge: SsrMergeFeature,
    histories: FxHashMap<TemporalDomainKey, SsrHistoryDomain>,
}

#[derive(Debug, Clone, Copy)]
struct SsrHistoryDomain {
    set_id: HistorySetId,
    full_resolution: (u32, u32),
    last_planned_frame: u64,
}

#[derive(Default)]
struct SsrRawFeature {
    pipelines: FxHashMap<(u32, bool), RenderPipelineId>,
    layout: Option<Tracked<wgpu::BindGroupLayout>>,
}

#[derive(Default)]
struct SsrTemporalFeature {
    pipeline_id: Option<RenderPipelineId>,
    layout: Option<Tracked<wgpu::BindGroupLayout>>,
}

#[derive(Default)]
struct SsrSpatialFeature {
    pipeline_id: Option<RenderPipelineId>,
    layout: Option<Tracked<wgpu::BindGroupLayout>>,
}

#[derive(Default)]
struct SsrMergeFeature {
    pipeline_id: Option<RenderPipelineId>,
    layout: Option<Tracked<wgpu::BindGroupLayout>>,
}

impl Default for SsrFeature {
    fn default() -> Self {
        Self::new()
    }
}

impl SsrFeature {
    #[must_use]
    pub fn new() -> Self {
        Self {
            raw: SsrRawFeature::default(),
            temporal: SsrTemporalFeature::default(),
            spatial: SsrSpatialFeature::default(),
            merge: SsrMergeFeature::default(),
            histories: FxHashMap::default(),
        }
    }

    /// Capture POD settings and plan logical reflection/meta history. No WGPU
    /// object is created, no buffer is uploaded, and the scene-owned
    /// [`CpuBuffer`] remains unchanged.
    #[allow(clippy::too_many_arguments)]
    pub fn extract(
        &mut self,
        histories: &mut HistoryRegistry,
        scene_id: u32,
        camera: &RenderCamera,
        temporal_serial: u64,
        source_uniforms: &CpuBuffer<SsrUniforms>,
        size: (u32, u32),
        renderer_frame: u64,
        _frame_index: u32,
        trace_diagnostics: bool,
        global_state_key: GlobalStateKey,
    ) -> SsrSnapshot {
        let uniforms = *source_uniforms.read();
        self.extract_published(
            histories,
            scene_id,
            camera,
            temporal_serial,
            uniforms,
            size,
            renderer_frame,
            trace_diagnostics,
            global_state_key,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn extract_published(
        &mut self,
        histories: &mut HistoryRegistry,
        scene_id: u32,
        camera: &RenderCamera,
        temporal_serial: u64,
        mut uniforms: SsrUniforms,
        size: (u32, u32),
        renderer_frame: u64,
        trace_diagnostics: bool,
        global_state_key: GlobalStateKey,
    ) -> SsrSnapshot {
        let history_key = TemporalDomainKey::new(scene_id, camera.camera_id);
        if self.histories.get(&history_key).is_some_and(|domain| {
            renderer_frame.saturating_sub(domain.last_planned_frame) > TEMPORAL_DOMAIN_TTL_FRAMES
        }) {
            let expired = self
                .histories
                .remove(&history_key)
                .expect("expired SSR history domain must exist");
            let removed = histories.remove_set(expired.set_id);
            debug_assert!(removed, "SSR history domain lost its registry set");
        }
        let (set_id, full_resolution_changed) =
            if let Some(domain) = self.histories.get_mut(&history_key) {
                let changed = domain.full_resolution != size;
                domain.full_resolution = size;
                domain.last_planned_frame = renderer_frame;
                (domain.set_id, changed)
            } else {
                let id = histories.create_set();
                self.histories.insert(
                    history_key,
                    SsrHistoryDomain {
                        set_id: id,
                        full_resolution: size,
                        last_planned_frame: renderer_frame,
                    },
                );
                (id, false)
            };

        let trace_resolution = ssr_trace_resolution(size.0, size.1, uniforms.denoise_params.y != 0);
        uniforms.full_resolution = glam::Vec4::new(
            size.0 as f32,
            size.1 as f32,
            1.0 / size.0.max(1) as f32,
            1.0 / size.1.max(1) as f32,
        );
        uniforms.projection_inverse = camera.unjittered_projection.inverse();
        uniforms.previous_view_projection_inverse =
            (camera.unjittered_projection * camera.view_matrix).inverse();
        // Sampling advances with this history domain, even when cameras alternate.
        uniforms.frame_params.x = temporal_serial as u32;
        uniforms.temporal_params.z = camera.near.max(0.0001);

        let history_desc = TextureDesc::new_2d(
            trace_resolution.0,
            trace_resolution.1,
            SSR_TEXTURE_FORMAT,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
        );
        let history = histories.plan_set(
            set_id,
            // Reflection, geometric metadata, and virtual depth with shading
            // normal/validity are published atomically as one history set.
            [history_desc; 3],
            temporal_serial,
            camera.camera_cut != 0 || full_resolution_changed,
        );

        uniforms.frame_params.w &= !SSR_RUNTIME_HISTORY_MASK;
        if history.valid {
            uniforms.frame_params.w |= SSR_HISTORY_FLAG_VALID;
        }
        if camera.camera_cut != 0 {
            uniforms.frame_params.w |= SSR_HISTORY_FLAG_CAMERA_CUT;
        }

        SsrSnapshot {
            uniforms,
            history,
            trace_resolution,
            max_steps: uniforms.frame_params.y,
            trace_diagnostics,
            global_state_key,
        }
    }

    /// Retire history for scene/camera domains that have not planned an SSR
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
                debug_assert!(removed, "SSR history domain lost its registry set");
            }
            live
        });
        before - self.histories.len()
    }

    /// Emit Trace → Temporal → Spatial → Merge. Temporal renders directly into
    /// the next persistent reflection/meta bank, eliminating both archive-copy
    /// passes while keeping history publication conditional on DPE liveness.
    #[allow(clippy::too_many_arguments)]
    pub fn add_to_graph<'a>(
        &'a mut self,
        ctx: &mut GraphBuilderContext<'a, '_>,
        snapshot: SsrSnapshot,
        current_color: TextureNodeId,
        scene_depth: TextureNodeId,
        scene_hiz: TextureNodeId,
        scene_normals: TextureNodeId,
        velocity: TextureNodeId,
        material_mrt: TextureNodeId,
        specular_mrt: TextureNodeId,
        reflectance_mrt: TextureNodeId,
        indirect_specular_mrt: TextureNodeId,
    ) -> SsrOutputs {
        let raw_feature = &mut self.raw;
        let temporal_feature = &mut self.temporal;
        let spatial_feature = &mut self.spatial;
        let merge_feature = &mut self.merge;

        ctx.with_group("SSR_System", |ctx| {
            let previous_reflection = ctx.graph.import_persistent_texture(
                "SSR_History_Reflection_Previous",
                snapshot.history.previous[0],
            );
            let previous_meta = ctx.graph.import_persistent_texture(
                "SSR_History_Meta_Previous",
                snapshot.history.previous[1],
            );
            let next_reflection = ctx
                .graph
                .import_persistent_texture("SSR_History_Reflection_Next", snapshot.history.next[0]);
            let next_meta = ctx
                .graph
                .import_persistent_texture("SSR_History_Meta_Next", snapshot.history.next[1]);

            let previous_virtual_depth = ctx.graph.import_persistent_texture(
                "SSR_History_Virtual_Depth_Previous",
                snapshot.history.previous[2],
            );
            let next_virtual_depth = ctx.graph.import_persistent_texture(
                "SSR_History_Virtual_Depth_Next",
                snapshot.history.next[2],
            );

            let raw_desc = TextureDesc::new_2d(
                snapshot.trace_resolution.0,
                snapshot.trace_resolution.1,
                SSR_TEXTURE_FORMAT,
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            );
            let uniforms_desc = BufferDesc::new(
                size_of::<SsrUniforms>() as u64,
                wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            );

            let (raw_reflection, raw_parallax, raw_diagnostic, uniforms_buffer) =
                ctx.graph.add_pass("SSR_Trace", |builder| {
                    builder.demand_global_state(snapshot.global_state_key);
                    builder.read_texture(scene_depth);
                    builder.read_texture(scene_normals);
                    builder.read_texture(current_color);
                    builder.read_texture(scene_hiz);
                    builder.read_texture(material_mrt);
                    // Both HDR alpha channels carry the evaluated shading normal.
                    builder.read_texture(specular_mrt);
                    builder.read_texture(previous_virtual_depth);
                    builder.read_texture(reflectance_mrt);
                    builder.read_texture(velocity);
                    builder.read_texture(previous_meta);
                    builder.read_texture(indirect_specular_mrt);

                    let uniforms_buffer = builder.create_buffer("SSR_Uniforms", uniforms_desc);
                    let output_reflection = builder.create_texture("SSR_Raw_Reflection", raw_desc);
                    let output_parallax = builder.create_texture("SSR_Raw_Parallax", raw_desc);
                    let output_diagnostic = snapshot
                        .trace_diagnostics
                        .then(|| builder.create_texture("SSR_Raw_Diagnostic", raw_desc));
                    let node = SsrTraceNode {
                        feature: raw_feature,
                        global_state_key: snapshot.global_state_key,
                        max_steps: snapshot.max_steps,
                        trace_diagnostics: snapshot.trace_diagnostics,
                        uniforms_data: snapshot.uniforms,
                        scene_depth,
                        scene_normals,
                        source_color: current_color,
                        scene_hiz,
                        material_mrt,
                        reflectance_mrt,
                        velocity,
                        history_meta: previous_meta,
                        virtual_depth_history: previous_virtual_depth,
                        specular_mrt,
                        indirect_specular_mrt,
                        output_parallax,
                        uniforms: uniforms_buffer,
                        output_reflection,
                        output_diagnostic,
                        pipeline_id: None,
                        bind_group: None,
                    };

                    (
                        node,
                        (
                            output_reflection,
                            output_parallax,
                            output_diagnostic,
                            uniforms_buffer,
                        ),
                    )
                });

            ctx.graph.add_pass("SSR_Temporal", |builder| {
                builder.read_texture(specular_mrt);
                builder.read_texture(indirect_specular_mrt);
                builder.demand_global_state(snapshot.global_state_key);
                builder.read_texture(raw_reflection);
                builder.read_texture(raw_parallax);
                builder.read_texture(previous_virtual_depth);
                builder.read_texture(previous_reflection);
                builder.read_texture(scene_depth);
                builder.read_texture(scene_normals);
                builder.read_texture(previous_meta);
                builder.read_texture(velocity);
                builder.read_texture(material_mrt);
                builder.read_buffer(uniforms_buffer);
                builder.write_texture(next_reflection);
                builder.write_texture(next_meta);
                builder.write_texture(next_virtual_depth);

                let node = SsrTemporalNode {
                    feature: temporal_feature,
                    global_state_key: snapshot.global_state_key,
                    raw_reflection,
                    raw_parallax,
                    virtual_depth_history: previous_virtual_depth,
                    output_virtual_depth: next_virtual_depth,
                    reflection_history: previous_reflection,
                    specular_mrt,
                    indirect_specular_mrt,
                    scene_depth,
                    scene_normals,
                    history_meta: previous_meta,
                    velocity,
                    material_mrt,
                    uniforms: uniforms_buffer,
                    output_reflection: next_reflection,
                    output_meta: next_meta,
                    pipeline_id: None,
                    bind_group: None,
                };

                (node, ())
            });
            ctx.graph.register_history_commit(
                snapshot.history.commit,
                &[next_reflection, next_meta, next_virtual_depth],
            );

            let clean_desc = TextureDesc::new_2d(
                snapshot.trace_resolution.0,
                snapshot.trace_resolution.1,
                SSR_TEXTURE_FORMAT,
                wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
            );
            let clean_reflection = ctx.graph.add_pass("SSR_Resolve", |builder| {
                builder.read_texture(next_virtual_depth);
                builder.read_texture(next_reflection);
                builder.read_texture(scene_depth);
                builder.read_texture(scene_normals);
                builder.read_texture(material_mrt);
                builder.read_buffer(uniforms_buffer);

                let output = builder.create_texture("SSR_Clean_Reflection", clean_desc);
                let node = SsrSpatialNode {
                    feature: spatial_feature,
                    input_reflection: next_reflection,
                    current_shading: next_virtual_depth,
                    scene_depth,
                    scene_normals,
                    material_mrt,
                    uniforms: uniforms_buffer,
                    output,
                    pipeline_id: None,
                    bind_group: None,
                };
                (node, output)
            });

            let merged_desc = TextureDesc::new_2d(
                ctx.frame_config.width,
                ctx.frame_config.height,
                HDR_TEXTURE_FORMAT,
                wgpu::TextureUsages::RENDER_ATTACHMENT
                    | wgpu::TextureUsages::TEXTURE_BINDING
                    | wgpu::TextureUsages::COPY_SRC,
            );
            let merged_color = ctx.graph.add_pass("SSR_Merge", |builder| {
                builder.read_texture(specular_mrt);
                builder.read_texture(next_virtual_depth);
                builder.demand_global_state(snapshot.global_state_key);
                builder.read_texture(current_color);
                builder.read_texture(clean_reflection);
                builder.read_texture(raw_parallax);
                builder.read_texture(velocity);
                builder.read_texture(material_mrt);
                builder.read_texture(indirect_specular_mrt);
                builder.read_texture(scene_depth);
                builder.read_texture(scene_normals);
                builder.read_buffer(uniforms_buffer);

                let output = builder.create_texture("SSR_Merged_Color", merged_desc);
                let node = SsrMergeNode {
                    feature: merge_feature,
                    global_state_key: snapshot.global_state_key,
                    current_color,
                    specular_mrt,
                    current_shading: next_virtual_depth,
                    clean_reflection,
                    raw_parallax,
                    velocity,
                    material_mrt,
                    indirect_specular_mrt,
                    scene_depth,
                    scene_normals,
                    uniforms: uniforms_buffer,
                    output,
                    pipeline_id: None,
                    bind_group: None,
                };
                (node, output)
            });

            #[cfg(not(feature = "debug_view"))]
            let _ = raw_diagnostic;

            SsrOutputs {
                merged_color,
                #[cfg(feature = "debug_view")]
                raw_reflection,
                #[cfg(feature = "debug_view")]
                clean_reflection,
                #[cfg(feature = "debug_view")]
                raw_diagnostic,
            }
        })
    }
}

impl SsrRawFeature {
    fn ensure_resources(
        &mut self,
        ctx: &mut PrepareContext<'_>,
        global_state_key: GlobalStateKey,
        max_steps: u32,
        trace_diagnostics: bool,
    ) {
        let variant = (max_steps, trace_diagnostics);
        if self.pipelines.contains_key(&variant) && self.layout.is_some() {
            return;
        }

        let global_state = ctx
            .global_states
            .get(global_state_key)
            .expect("SSR trace: global binding state must exist before RDG prepare");
        let mut options = global_shader_options::<SsrUniforms>(global_state.binding_wgsl.as_str());
        let max_steps_define = max_steps.to_string();
        options.inject_code("ssr_max_steps", &max_steps_define);
        if trace_diagnostics {
            options.add_define("SSR_TRACE_DIAGNOSTICS", "1");
        }

        let (module, shader_hash) = ctx.shader_manager.get_or_compile(
            ctx.device,
            ShaderSource::File("entry/features/ssr/trace"),
            &options,
        );
        let reflection_target = color_target(SSR_TEXTURE_FORMAT);
        let key = if trace_diagnostics {
            FullscreenPipelineKey::fullscreen(
                shader_hash,
                smallvec::smallvec![
                    reflection_target,
                    color_target(SSR_TEXTURE_FORMAT),
                    color_target(SSR_TEXTURE_FORMAT)
                ],
                None,
            )
        } else {
            FullscreenPipelineKey::fullscreen(
                shader_hash,
                smallvec::smallvec![reflection_target, color_target(SSR_TEXTURE_FORMAT)],
                None,
            )
        };

        let pipeline_id = if let Some(id) = ctx.pipeline_cache.get_fullscreen_pipeline_id(&key) {
            self.layout = Some(ctx.pipeline_cache.get_tracked_layout(id, 1).clone());
            id
        } else {
            let local_layout = self
                .layout
                .clone()
                .unwrap_or_else(|| create_raw_layout(ctx.device));
            let pipeline_layout =
                ctx.device
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("SSR Trace Pipeline Layout"),
                        bind_group_layouts: &[Some(&global_state.layout), Some(&local_layout)],
                        immediate_size: 0,
                    });
            let id = ctx.pipeline_cache.get_or_create_fullscreen(
                ctx.device,
                module,
                &pipeline_layout,
                &key,
                "SSR Trace Pipeline",
            );
            register_global_and_local_layouts(ctx, id, global_state, local_layout.clone());
            self.layout = Some(local_layout);
            id
        };
        self.pipelines.insert(variant, pipeline_id);
    }

    fn pipeline_id(&self, max_steps: u32, trace_diagnostics: bool) -> RenderPipelineId {
        self.pipelines
            .get(&(max_steps, trace_diagnostics))
            .copied()
            .expect("SSR trace pipeline must be prepared by the live trace node")
    }

    fn layout(&self) -> &Tracked<wgpu::BindGroupLayout> {
        self.layout
            .as_ref()
            .expect("SSR trace layout must be prepared by the live trace node")
    }
}

impl SsrTemporalFeature {
    fn ensure_resources(&mut self, ctx: &mut PrepareContext<'_>, global_state_key: GlobalStateKey) {
        if self.pipeline_id.is_some() && self.layout.is_some() {
            return;
        }

        let global_state = ctx
            .global_states
            .get(global_state_key)
            .expect("SSR temporal: global binding state must exist before RDG prepare");
        let options = global_shader_options::<SsrUniforms>(global_state.binding_wgsl.as_str());
        let (module, shader_hash) = ctx.shader_manager.get_or_compile(
            ctx.device,
            ShaderSource::File("entry/features/ssr/temporal"),
            &options,
        );
        let key = FullscreenPipelineKey::fullscreen(
            shader_hash,
            smallvec::smallvec![
                color_target(SSR_TEXTURE_FORMAT),
                color_target(SSR_TEXTURE_FORMAT),
                color_target(SSR_TEXTURE_FORMAT),
            ],
            None,
        );

        let pipeline_id = if let Some(id) = ctx.pipeline_cache.get_fullscreen_pipeline_id(&key) {
            self.layout = Some(ctx.pipeline_cache.get_tracked_layout(id, 1).clone());
            id
        } else {
            let local_layout = create_temporal_layout(ctx.device);
            let pipeline_layout =
                ctx.device
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("SSR Temporal Pipeline Layout"),
                        bind_group_layouts: &[Some(&global_state.layout), Some(&local_layout)],
                        immediate_size: 0,
                    });
            let id = ctx.pipeline_cache.get_or_create_fullscreen(
                ctx.device,
                module,
                &pipeline_layout,
                &key,
                "SSR Temporal Pipeline",
            );
            register_global_and_local_layouts(ctx, id, global_state, local_layout.clone());
            self.layout = Some(local_layout);
            id
        };
        self.pipeline_id = Some(pipeline_id);
    }

    fn pipeline_id(&self) -> RenderPipelineId {
        self.pipeline_id
            .expect("SSR temporal pipeline must be prepared by the live temporal node")
    }

    fn layout(&self) -> &Tracked<wgpu::BindGroupLayout> {
        self.layout
            .as_ref()
            .expect("SSR temporal layout must be prepared by the live temporal node")
    }
}

impl SsrSpatialFeature {
    fn ensure_resources(&mut self, ctx: &mut PrepareContext<'_>) {
        if self.pipeline_id.is_some() && self.layout.is_some() {
            return;
        }

        let mut options = ShaderCompilationOptions::default();
        options.add_define(
            "struct_definitions",
            SsrUniforms::wgsl_struct_def("SsrUniforms").as_str(),
        );
        let (module, shader_hash) = ctx.shader_manager.get_or_compile(
            ctx.device,
            ShaderSource::File("entry/features/ssr/spatial_filter"),
            &options,
        );
        let key = FullscreenPipelineKey::fullscreen(
            shader_hash,
            smallvec::smallvec![color_target(SSR_TEXTURE_FORMAT)],
            None,
        );

        let pipeline_id = if let Some(id) = ctx.pipeline_cache.get_fullscreen_pipeline_id(&key) {
            self.layout = Some(ctx.pipeline_cache.get_tracked_layout(id, 0).clone());
            id
        } else {
            let layout = create_spatial_layout(ctx.device);
            let pipeline_layout =
                ctx.device
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("SSR Spatial Pipeline Layout"),
                        bind_group_layouts: &[Some(&layout)],
                        immediate_size: 0,
                    });
            let id = ctx.pipeline_cache.get_or_create_fullscreen(
                ctx.device,
                module,
                &pipeline_layout,
                &key,
                "SSR Spatial Pipeline",
            );
            ctx.pipeline_cache
                .register_render_layouts(id, smallvec::smallvec![layout.clone()]);
            self.layout = Some(layout);
            id
        };
        self.pipeline_id = Some(pipeline_id);
    }

    fn pipeline_id(&self) -> RenderPipelineId {
        self.pipeline_id
            .expect("SSR spatial pipeline must be prepared by the live spatial node")
    }

    fn layout(&self) -> &Tracked<wgpu::BindGroupLayout> {
        self.layout
            .as_ref()
            .expect("SSR spatial layout must be prepared by the live spatial node")
    }
}

impl SsrMergeFeature {
    fn ensure_resources(&mut self, ctx: &mut PrepareContext<'_>, global_state_key: GlobalStateKey) {
        if self.pipeline_id.is_some() && self.layout.is_some() {
            return;
        }

        let global_state = ctx
            .global_states
            .get(global_state_key)
            .expect("SSR merge: global binding state must exist before RDG prepare");
        let options = global_shader_options::<SsrUniforms>(global_state.binding_wgsl.as_str());
        let (module, shader_hash) = ctx.shader_manager.get_or_compile(
            ctx.device,
            ShaderSource::File("entry/features/ssr/merge"),
            &options,
        );
        let key = FullscreenPipelineKey::fullscreen(
            shader_hash,
            smallvec::smallvec![color_target(HDR_TEXTURE_FORMAT)],
            None,
        );

        let pipeline_id = if let Some(id) = ctx.pipeline_cache.get_fullscreen_pipeline_id(&key) {
            self.layout = Some(ctx.pipeline_cache.get_tracked_layout(id, 1).clone());
            id
        } else {
            let local_layout = create_merge_layout(ctx.device);
            let pipeline_layout =
                ctx.device
                    .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                        label: Some("SSR Merge Pipeline Layout"),
                        bind_group_layouts: &[Some(&global_state.layout), Some(&local_layout)],
                        immediate_size: 0,
                    });
            let id = ctx.pipeline_cache.get_or_create_fullscreen(
                ctx.device,
                module,
                &pipeline_layout,
                &key,
                "SSR Merge Pipeline",
            );
            register_global_and_local_layouts(ctx, id, global_state, local_layout.clone());
            self.layout = Some(local_layout);
            id
        };
        self.pipeline_id = Some(pipeline_id);
    }

    fn pipeline_id(&self) -> RenderPipelineId {
        self.pipeline_id
            .expect("SSR merge pipeline must be prepared by the live merge node")
    }

    fn layout(&self) -> &Tracked<wgpu::BindGroupLayout> {
        self.layout
            .as_ref()
            .expect("SSR merge layout must be prepared by the live merge node")
    }
}

fn global_shader_options<T: WgslStruct>(binding_wgsl: &str) -> ShaderCompilationOptions {
    let mut options = ShaderCompilationOptions::default();
    options.add_define(
        "struct_definitions",
        T::wgsl_struct_def("SsrUniforms").as_str(),
    );
    options.inject_code("binding_code", binding_wgsl);
    options.inject_code(
        "scene_lighting_structs",
        myth_resources::uniforms::scene_lighting_structs_wgsl(),
    );
    options
}

fn register_global_and_local_layouts(
    ctx: &mut PrepareContext<'_>,
    pipeline_id: RenderPipelineId,
    global_state: &crate::core::gpu::GpuGlobalState,
    local_layout: Tracked<wgpu::BindGroupLayout>,
) {
    let global_layout = Tracked::with_id(global_state.layout.clone(), global_state.layout_id);
    ctx.pipeline_cache.register_render_layouts(
        pipeline_id,
        smallvec::smallvec![global_layout, local_layout],
    );
}

fn color_target(format: wgpu::TextureFormat) -> ColorTargetKey {
    ColorTargetKey::from(wgpu::ColorTargetState {
        format,
        blend: Some(wgpu::BlendState::REPLACE),
        write_mask: wgpu::ColorWrites::ALL,
    })
}

fn create_raw_layout(device: &wgpu::Device) -> Tracked<wgpu::BindGroupLayout> {
    let fragment = wgpu::ShaderStages::FRAGMENT;
    Tracked::new(
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("SSR Trace Layout"),
            entries: &[
                texture_2d(0, fragment, wgpu::TextureSampleType::Depth),
                texture_2d(
                    1,
                    fragment,
                    wgpu::TextureSampleType::Float { filterable: true },
                ),
                texture_2d(
                    2,
                    fragment,
                    wgpu::TextureSampleType::Float { filterable: true },
                ),
                texture_2d(
                    3,
                    fragment,
                    wgpu::TextureSampleType::Float { filterable: false },
                ),
                texture_2d(
                    4,
                    fragment,
                    wgpu::TextureSampleType::Float { filterable: true },
                ),
                texture_2d(
                    5,
                    fragment,
                    wgpu::TextureSampleType::Float { filterable: true },
                ),
                sampler(6, fragment, wgpu::SamplerBindingType::Filtering),
                sampler(7, fragment, wgpu::SamplerBindingType::NonFiltering),
                uniform_buffer(8, fragment),
                texture(
                    9,
                    fragment,
                    wgpu::TextureSampleType::Float { filterable: true },
                    blue_noise_view_dimension(),
                    false,
                ),
                sampler(10, fragment, wgpu::SamplerBindingType::Filtering),
                texture_2d(
                    11,
                    fragment,
                    wgpu::TextureSampleType::Float { filterable: false },
                ),
                texture_2d(
                    12,
                    fragment,
                    wgpu::TextureSampleType::Float { filterable: false },
                ),
                texture_2d(
                    13,
                    fragment,
                    wgpu::TextureSampleType::Float { filterable: true },
                ),
                texture_2d(
                    14,
                    fragment,
                    wgpu::TextureSampleType::Float { filterable: true },
                ),
                texture_2d(
                    15,
                    fragment,
                    wgpu::TextureSampleType::Float { filterable: false },
                ),
            ],
        }),
    )
}

fn create_temporal_layout(device: &wgpu::Device) -> Tracked<wgpu::BindGroupLayout> {
    let fragment = wgpu::ShaderStages::FRAGMENT;
    Tracked::new(
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("SSR Temporal Layout"),
            entries: &[
                texture_2d(
                    0,
                    fragment,
                    wgpu::TextureSampleType::Float { filterable: true },
                ),
                texture_2d(
                    1,
                    fragment,
                    wgpu::TextureSampleType::Float { filterable: true },
                ),
                texture_2d(2, fragment, wgpu::TextureSampleType::Depth),
                texture_2d(
                    3,
                    fragment,
                    wgpu::TextureSampleType::Float { filterable: true },
                ),
                texture_2d(
                    4,
                    fragment,
                    wgpu::TextureSampleType::Float { filterable: true },
                ),
                texture_2d(
                    5,
                    fragment,
                    wgpu::TextureSampleType::Float { filterable: false },
                ),
                texture_2d(
                    6,
                    fragment,
                    wgpu::TextureSampleType::Float { filterable: true },
                ),
                sampler(7, fragment, wgpu::SamplerBindingType::Filtering),
                sampler(8, fragment, wgpu::SamplerBindingType::NonFiltering),
                uniform_buffer(9, fragment),
                texture_2d(
                    10,
                    fragment,
                    wgpu::TextureSampleType::Float { filterable: false },
                ),
                texture_2d(
                    11,
                    fragment,
                    wgpu::TextureSampleType::Float { filterable: false },
                ),
                texture_2d(
                    12,
                    fragment,
                    wgpu::TextureSampleType::Float { filterable: true },
                ),
                texture_2d(
                    13,
                    fragment,
                    wgpu::TextureSampleType::Float { filterable: true },
                ),
            ],
        }),
    )
}

fn create_spatial_layout(device: &wgpu::Device) -> Tracked<wgpu::BindGroupLayout> {
    let fragment = wgpu::ShaderStages::FRAGMENT;
    Tracked::new(
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("SSR Spatial Layout"),
            entries: &[
                texture_2d(
                    0,
                    fragment,
                    wgpu::TextureSampleType::Float { filterable: true },
                ),
                texture_2d(1, fragment, wgpu::TextureSampleType::Depth),
                texture_2d(
                    2,
                    fragment,
                    wgpu::TextureSampleType::Float { filterable: true },
                ),
                texture_2d(
                    3,
                    fragment,
                    wgpu::TextureSampleType::Float { filterable: true },
                ),
                sampler(4, fragment, wgpu::SamplerBindingType::Filtering),
                sampler(5, fragment, wgpu::SamplerBindingType::NonFiltering),
                uniform_buffer(6, fragment),
                texture_2d(
                    7,
                    fragment,
                    wgpu::TextureSampleType::Float { filterable: true },
                ),
            ],
        }),
    )
}

fn create_merge_layout(device: &wgpu::Device) -> Tracked<wgpu::BindGroupLayout> {
    let fragment = wgpu::ShaderStages::FRAGMENT;
    Tracked::new(
        device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("SSR Merge Layout"),
            entries: &[
                texture_2d(
                    0,
                    fragment,
                    wgpu::TextureSampleType::Float { filterable: true },
                ),
                texture_2d(
                    1,
                    fragment,
                    wgpu::TextureSampleType::Float { filterable: true },
                ),
                texture_2d(
                    2,
                    fragment,
                    wgpu::TextureSampleType::Float { filterable: true },
                ),
                texture_2d(
                    3,
                    fragment,
                    wgpu::TextureSampleType::Float { filterable: true },
                ),
                texture_2d(4, fragment, wgpu::TextureSampleType::Depth),
                texture_2d(
                    5,
                    fragment,
                    wgpu::TextureSampleType::Float { filterable: true },
                ),
                sampler(6, fragment, wgpu::SamplerBindingType::Filtering),
                sampler(7, fragment, wgpu::SamplerBindingType::NonFiltering),
                uniform_buffer(8, fragment),
                texture_2d(
                    9,
                    fragment,
                    wgpu::TextureSampleType::Float { filterable: false },
                ),
                texture_2d(
                    10,
                    fragment,
                    wgpu::TextureSampleType::Float { filterable: false },
                ),
                texture_2d(
                    11,
                    fragment,
                    wgpu::TextureSampleType::Float { filterable: true },
                ),
                texture_2d(
                    12,
                    fragment,
                    wgpu::TextureSampleType::Float { filterable: true },
                ),
            ],
        }),
    )
}

struct SsrTraceNode<'a> {
    specular_mrt: TextureNodeId,
    indirect_specular_mrt: TextureNodeId,
    virtual_depth_history: TextureNodeId,
    feature: &'a mut SsrRawFeature,
    global_state_key: GlobalStateKey,
    max_steps: u32,
    trace_diagnostics: bool,
    uniforms_data: SsrUniforms,
    scene_depth: TextureNodeId,
    scene_normals: TextureNodeId,
    source_color: TextureNodeId,
    scene_hiz: TextureNodeId,
    material_mrt: TextureNodeId,
    reflectance_mrt: TextureNodeId,
    velocity: TextureNodeId,
    history_meta: TextureNodeId,
    output_parallax: TextureNodeId,
    uniforms: BufferNodeId,
    output_reflection: TextureNodeId,
    output_diagnostic: Option<TextureNodeId>,
    pipeline_id: Option<RenderPipelineId>,
    bind_group: Option<PreparedBindGroupId>,
}

impl<'a> PassNode<'a> for SsrTraceNode<'a> {
    fn prepare(&mut self, ctx: &mut PrepareContext<'a>) {
        self.feature.ensure_resources(
            ctx,
            self.global_state_key,
            self.max_steps,
            self.trace_diagnostics,
        );
        self.pipeline_id = Some(
            self.feature
                .pipeline_id(self.max_steps, self.trace_diagnostics),
        );
        ctx.write_buffer(self.uniforms, 0, bytemuck::bytes_of(&self.uniforms_data));

        let layout = self.feature.layout().clone();
        let blue_noise_view = ctx.system_textures.blue_noise.clone();
        let blue_noise_sampler = ctx.system_textures.blue_noise_sampler.clone();
        self.bind_group = Some(
            ctx.build_bind_group(&layout, Some("SSR Trace BG"))
                .bind_texture(0, self.scene_depth)
                .bind_texture(1, self.scene_normals)
                .bind_texture(2, self.source_color)
                .bind_texture(3, self.scene_hiz)
                .bind_texture(4, self.material_mrt)
                .bind_texture(5, self.reflectance_mrt)
                .bind_common_sampler(6, CommonSampler::LinearClamp)
                .bind_common_sampler(7, CommonSampler::NearestClamp)
                .bind_buffer(8, self.uniforms)
                .bind_tracked_texture_view(9, &blue_noise_view)
                .bind_tracked_sampler(10, &blue_noise_sampler)
                .bind_texture(11, self.velocity)
                .bind_texture(12, self.history_meta)
                .bind_texture(13, self.specular_mrt)
                .bind_texture(14, self.indirect_specular_mrt)
                .bind_texture(15, self.virtual_depth_history)
                .build(),
        );
    }

    fn execute(&self, ctx: &ExecuteContext, encoder: &mut wgpu::CommandEncoder) {
        let attachments = if let Some(output_diagnostic) = self.output_diagnostic {
            vec![
                ctx.get_color_attachment(self.output_reflection, RenderTargetOps::DontCare, None),
                ctx.get_color_attachment(self.output_parallax, RenderTargetOps::DontCare, None),
                ctx.get_color_attachment(output_diagnostic, RenderTargetOps::DontCare, None),
            ]
        } else {
            vec![
                ctx.get_color_attachment(self.output_reflection, RenderTargetOps::DontCare, None),
                ctx.get_color_attachment(self.output_parallax, RenderTargetOps::DontCare, None),
            ]
        };

        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("SSR Trace Pass"),
            color_attachments: &attachments,
            depth_stencil_attachment: None,
            ..Default::default()
        });
        pass.set_pipeline(
            ctx.pipeline_cache
                .get_render_pipeline(self.pipeline_id.expect("SSR trace pipeline not prepared")),
        );
        pass.set_bind_group(
            0,
            ctx.global_bind_group.expect(
                "SSR_Trace scene Global Group 0 is missing; its demand was not declared or finalized",
            ),
            &[],
        );
        pass.set_bind_group(
            1,
            ctx.resolve_prepared_bind_group(self.bind_group.expect("SSR trace BG missing")),
            &[],
        );
        pass.draw(0..3, 0..1);
    }
}

struct SsrTemporalNode<'a> {
    specular_mrt: TextureNodeId,
    indirect_specular_mrt: TextureNodeId,
    feature: &'a mut SsrTemporalFeature,
    global_state_key: GlobalStateKey,
    raw_reflection: TextureNodeId,
    raw_parallax: TextureNodeId,
    virtual_depth_history: TextureNodeId,
    output_virtual_depth: TextureNodeId,
    reflection_history: TextureNodeId,
    scene_depth: TextureNodeId,
    scene_normals: TextureNodeId,
    history_meta: TextureNodeId,
    velocity: TextureNodeId,
    material_mrt: TextureNodeId,
    uniforms: BufferNodeId,
    output_reflection: TextureNodeId,
    output_meta: TextureNodeId,
    pipeline_id: Option<RenderPipelineId>,
    bind_group: Option<PreparedBindGroupId>,
}

impl<'a> PassNode<'a> for SsrTemporalNode<'a> {
    fn prepare(&mut self, ctx: &mut PrepareContext<'a>) {
        self.feature.ensure_resources(ctx, self.global_state_key);
        self.pipeline_id = Some(self.feature.pipeline_id());
        let layout = self.feature.layout().clone();
        self.bind_group = Some(
            crate::myth_bind_group!(ctx, &layout, Some("SSR Temporal BG"), [
                0 => self.raw_reflection,
                1 => self.reflection_history,
                2 => self.scene_depth,
                3 => self.scene_normals,
                4 => self.history_meta,
                5 => self.velocity,
                6 => self.material_mrt,
                7 => CommonSampler::LinearClamp,
                8 => CommonSampler::NearestClamp,
                9 => self.uniforms,
                10 => self.raw_parallax,
                11 => self.virtual_depth_history,
                12 => self.specular_mrt,
                13 => self.indirect_specular_mrt,
            ]),
        );
    }

    fn execute(&self, ctx: &ExecuteContext, encoder: &mut wgpu::CommandEncoder) {
        let attachments = [
            ctx.get_color_attachment(self.output_reflection, RenderTargetOps::DontCare, None),
            ctx.get_color_attachment(self.output_meta, RenderTargetOps::DontCare, None),
            ctx.get_color_attachment(self.output_virtual_depth, RenderTargetOps::DontCare, None),
        ];
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("SSR Temporal Pass"),
            color_attachments: &attachments,
            depth_stencil_attachment: None,
            ..Default::default()
        });
        pass.set_pipeline(
            ctx.pipeline_cache.get_render_pipeline(
                self.pipeline_id
                    .expect("SSR temporal pipeline not prepared"),
            ),
        );
        pass.set_bind_group(
            0,
            ctx.global_bind_group.expect(
                "SSR_Temporal scene Global Group 0 is missing; its demand was not declared or finalized",
            ),
            &[],
        );
        pass.set_bind_group(
            1,
            ctx.resolve_prepared_bind_group(self.bind_group.expect("SSR temporal BG missing")),
            &[],
        );
        pass.draw(0..3, 0..1);
    }
}

struct SsrSpatialNode<'a> {
    current_shading: TextureNodeId,
    feature: &'a mut SsrSpatialFeature,
    input_reflection: TextureNodeId,
    scene_depth: TextureNodeId,
    scene_normals: TextureNodeId,
    material_mrt: TextureNodeId,
    uniforms: BufferNodeId,
    output: TextureNodeId,
    pipeline_id: Option<RenderPipelineId>,
    bind_group: Option<PreparedBindGroupId>,
}

impl<'a> PassNode<'a> for SsrSpatialNode<'a> {
    fn prepare(&mut self, ctx: &mut PrepareContext<'a>) {
        self.feature.ensure_resources(ctx);
        self.pipeline_id = Some(self.feature.pipeline_id());
        let layout = self.feature.layout().clone();
        self.bind_group = Some(
            crate::myth_bind_group!(ctx, &layout, Some("SSR Spatial BG"), [
                0 => self.input_reflection,
                1 => self.scene_depth,
                2 => self.scene_normals,
                3 => self.material_mrt,
                4 => CommonSampler::LinearClamp,
                5 => CommonSampler::NearestClamp,
                6 => self.uniforms,
                7 => self.current_shading,
            ]),
        );
    }

    fn execute(&self, ctx: &ExecuteContext, encoder: &mut wgpu::CommandEncoder) {
        let output = ctx.get_color_attachment(self.output, RenderTargetOps::DontCare, None);
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("SSR Spatial Pass"),
            color_attachments: &[output],
            depth_stencil_attachment: None,
            ..Default::default()
        });
        pass.set_pipeline(
            ctx.pipeline_cache
                .get_render_pipeline(self.pipeline_id.expect("SSR spatial pipeline not prepared")),
        );
        pass.set_bind_group(
            0,
            ctx.resolve_prepared_bind_group(self.bind_group.expect("SSR spatial BG missing")),
            &[],
        );
        pass.draw(0..3, 0..1);
    }
}

struct SsrMergeNode<'a> {
    current_shading: TextureNodeId,
    specular_mrt: TextureNodeId,
    feature: &'a mut SsrMergeFeature,
    global_state_key: GlobalStateKey,
    current_color: TextureNodeId,
    clean_reflection: TextureNodeId,
    raw_parallax: TextureNodeId,
    velocity: TextureNodeId,
    material_mrt: TextureNodeId,
    indirect_specular_mrt: TextureNodeId,
    scene_depth: TextureNodeId,
    scene_normals: TextureNodeId,
    uniforms: BufferNodeId,
    output: TextureNodeId,
    pipeline_id: Option<RenderPipelineId>,
    bind_group: Option<PreparedBindGroupId>,
}

impl<'a> PassNode<'a> for SsrMergeNode<'a> {
    fn prepare(&mut self, ctx: &mut PrepareContext<'a>) {
        self.feature.ensure_resources(ctx, self.global_state_key);
        self.pipeline_id = Some(self.feature.pipeline_id());
        let layout = self.feature.layout().clone();
        self.bind_group = Some(
            crate::myth_bind_group!(ctx, &layout, Some("SSR Merge BG"), [
                0 => self.current_color,
                1 => self.clean_reflection,
                2 => self.material_mrt,
                3 => self.indirect_specular_mrt,
                4 => self.scene_depth,
                5 => self.scene_normals,
                6 => CommonSampler::LinearClamp,
                7 => CommonSampler::NearestClamp,
                8 => self.uniforms,
                9 => self.raw_parallax,
                10 => self.velocity,
                11 => self.specular_mrt,
                12 => self.current_shading,
            ]),
        );
    }

    fn execute(&self, ctx: &ExecuteContext, encoder: &mut wgpu::CommandEncoder) {
        let output = ctx.get_color_attachment(self.output, RenderTargetOps::DontCare, None);
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("SSR Merge Pass"),
            color_attachments: &[output],
            depth_stencil_attachment: None,
            ..Default::default()
        });
        pass.set_pipeline(
            ctx.pipeline_cache
                .get_render_pipeline(self.pipeline_id.expect("SSR merge pipeline not prepared")),
        );
        pass.set_bind_group(
            0,
            ctx.global_bind_group.expect(
                "SSR_Merge scene Global Group 0 is missing; its demand was not declared or finalized",
            ),
            &[],
        );
        pass.set_bind_group(
            1,
            ctx.resolve_prepared_bind_group(self.bind_group.expect("SSR merge BG missing")),
            &[],
        );
        pass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graph::core::graph::FrameConfig;
    use crate::graph::core::{FrameArena, GraphStorage, RenderGraph};
    use myth_resources::ssr::SsrSettings;
    use myth_scene::camera::Camera;

    const CUSTOM_RUNTIME_BIT: u32 = 1 << 7;

    fn camera(camera_id: u128) -> RenderCamera {
        let mut camera = Camera::new_perspective(45.0, 1.0, 0.1);
        let mut render_camera = camera.extract_render_camera();
        render_camera.camera_id = camera_id;
        render_camera.camera_cut = 0;
        render_camera
    }

    fn extract(
        feature: &mut SsrFeature,
        histories: &mut HistoryRegistry,
        settings: &SsrSettings,
        camera: &RenderCamera,
        temporal_serial: u64,
        size: (u32, u32),
    ) -> SsrSnapshot {
        feature.extract(
            histories,
            1,
            camera,
            temporal_serial,
            &settings.uniforms,
            size,
            temporal_serial,
            temporal_serial as u32,
            false,
            GlobalStateKey::new(1, 1),
        )
    }

    fn commit(histories: &mut HistoryRegistry, snapshot: &SsrSnapshot) {
        assert!(histories.commit(
            snapshot.history.commit,
            &snapshot.history.next.map(|texture| texture.id),
        ));
    }

    fn seeded_history(
        camera_id: u128,
        size: (u32, u32),
    ) -> (
        SsrFeature,
        HistoryRegistry,
        SsrSettings,
        RenderCamera,
        SsrSnapshot,
    ) {
        let mut feature = SsrFeature::new();
        let mut histories = HistoryRegistry::new();
        let settings = SsrSettings::default();
        let camera = camera(camera_id);
        let snapshot = extract(&mut feature, &mut histories, &settings, &camera, 1, size);
        commit(&mut histories, &snapshot);
        (feature, histories, settings, camera, snapshot)
    }

    #[test]
    fn trace_resolution_respects_quality_and_minimum_extent() {
        assert_eq!(ssr_trace_resolution(0, 0, true), (1, 1));
        assert_eq!(ssr_trace_resolution(1, 1, true), (1, 1));
        assert_eq!(ssr_trace_resolution(1920, 1080, true), (960, 540));
        assert_eq!(ssr_trace_resolution(2560, 1440, false), (2560, 1440));
    }

    #[test]
    fn extract_derives_runtime_flags_without_mutating_scene_uniforms() {
        let mut feature = SsrFeature::new();
        let mut histories = HistoryRegistry::new();
        let mut settings = SsrSettings::default();
        settings.set_history_flags(CUSTOM_RUNTIME_BIT);
        let camera = camera(7);
        let before = *settings.uniforms.read();

        let first = extract(
            &mut feature,
            &mut histories,
            &settings,
            &camera,
            1,
            (1920, 1080),
        );
        assert!(!first.history.valid);
        assert_eq!(first.uniforms.frame_params.w, CUSTOM_RUNTIME_BIT);
        assert_eq!(
            bytemuck::bytes_of(&*settings.uniforms.read()),
            bytemuck::bytes_of(&before),
        );

        commit(&mut histories, &first);
        let second = extract(
            &mut feature,
            &mut histories,
            &settings,
            &camera,
            2,
            (1920, 1080),
        );
        assert!(second.history.valid);
        assert_eq!(
            second.uniforms.frame_params.w,
            CUSTOM_RUNTIME_BIT | SSR_HISTORY_FLAG_VALID,
        );
        assert_eq!(
            bytemuck::bytes_of(&*settings.uniforms.read()),
            bytemuck::bytes_of(&before),
        );
    }

    #[test]
    fn history_resets_for_ssr_specific_discontinuities() {
        {
            let (mut feature, mut histories, mut settings, camera, _) =
                seeded_history(8, (1920, 1080));
            settings.set_half_resolution_enabled(false);

            let full_resolution = extract(
                &mut feature,
                &mut histories,
                &settings,
                &camera,
                2,
                (1920, 1080),
            );
            assert_eq!(full_resolution.trace_resolution, (1920, 1080));
            assert!(!full_resolution.history.valid);
        }

        {
            let (mut feature, mut histories, settings, camera, _) = seeded_history(9, (1920, 1080));

            let odd_resize = extract(
                &mut feature,
                &mut histories,
                &settings,
                &camera,
                2,
                (1921, 1080),
            );
            assert_eq!(odd_resize.trace_resolution, (961, 540));
            assert!(!odd_resize.history.valid);
        }

        {
            let (mut feature, mut histories, settings, mut camera, _) =
                seeded_history(10, (1920, 1080));
            camera.camera_cut = 1;

            let cut = extract(
                &mut feature,
                &mut histories,
                &settings,
                &camera,
                2,
                (1920, 1080),
            );
            assert!(!cut.history.valid);
            assert_ne!(cut.uniforms.frame_params.w & SSR_HISTORY_FLAG_CAMERA_CUT, 0);
        }

        {
            let (mut feature, mut histories, settings, camera, first) =
                seeded_history(11, (1280, 720));

            let reentered = extract(
                &mut feature,
                &mut histories,
                &settings,
                &camera,
                TEMPORAL_DOMAIN_TTL_FRAMES + 2,
                (1280, 720),
            );
            assert!(!reentered.history.valid);
            assert_ne!(reentered.history.commit.set_id, first.history.commit.set_id);
        }
    }

    struct TestRootNode;

    impl PassNode<'_> for TestRootNode {
        fn execute(&self, _ctx: &ExecuteContext, _encoder: &mut wgpu::CommandEncoder) {}
    }

    fn add_test_root(graph: &mut RenderGraph<'_>, source: TextureNodeId) {
        let output = graph.register_texture(
            "SSR_Test_Root_Output",
            TextureDesc::new_2d(
                1280,
                720,
                HDR_TEXTURE_FORMAT,
                wgpu::TextureUsages::RENDER_ATTACHMENT,
            ),
            true,
        );
        graph.add_pass("SSR_Test_Root", |builder| {
            builder.read_texture(source);
            builder.write_texture(output);
            (TestRootNode, ())
        });
    }

    #[test]
    fn root_demand_selects_exact_chain_and_domains_remain_independent() {
        #[derive(Clone, Copy)]
        enum RootDemand {
            #[cfg(feature = "debug_view")]
            TraceDiagnostic,
            #[cfg(feature = "debug_view")]
            Resolved,
            Merged,
        }

        let cases = [
            #[cfg(feature = "debug_view")]
            (
                "trace diagnostic",
                RootDemand::TraceDiagnostic,
                &["SSR_Trace", "SSR_Test_Root"][..],
                false,
            ),
            #[cfg(feature = "debug_view")]
            (
                "resolved",
                RootDemand::Resolved,
                &["SSR_Trace", "SSR_Temporal", "SSR_Resolve", "SSR_Test_Root"][..],
                true,
            ),
            (
                "merged",
                RootDemand::Merged,
                &[
                    "SSR_Trace",
                    "SSR_Temporal",
                    "SSR_Resolve",
                    "SSR_Merge",
                    "SSR_Test_Root",
                ][..],
                true,
            ),
        ];

        for (case_index, (name, demand, expected_live, expected_history_valid)) in
            cases.into_iter().enumerate()
        {
            let mut feature = SsrFeature::new();
            let mut histories = HistoryRegistry::new();
            let settings = SsrSettings::default();
            let camera = camera(20 + case_index as u128);
            let snapshot = extract(
                &mut feature,
                &mut histories,
                &settings,
                &camera,
                1,
                (1280, 720),
            );
            #[cfg(feature = "debug_view")]
            let snapshot = {
                let mut snapshot = snapshot;
                if matches!(demand, RootDemand::TraceDiagnostic) {
                    snapshot.trace_diagnostics = true;
                }
                snapshot
            };

            let mut storage = GraphStorage::new();
            let arena = FrameArena::new();
            let mut graph = RenderGraph::new(&mut storage, &arena);
            let sampled = wgpu::TextureUsages::TEXTURE_BINDING;
            let color = graph.import_late_external_texture(
                "SSR_Test_Color",
                TextureDesc::new_2d(1280, 720, HDR_TEXTURE_FORMAT, sampled),
            );
            let depth = graph.import_late_external_texture(
                "SSR_Test_Depth",
                TextureDesc::new_2d(1280, 720, wgpu::TextureFormat::Depth32Float, sampled),
            );
            let data = graph.import_late_external_texture(
                "SSR_Test_Data",
                TextureDesc::new_2d(1280, 720, SSR_TEXTURE_FORMAT, sampled),
            );
            let config = FrameConfig {
                width: 1280,
                height: 720,
                depth_format: wgpu::TextureFormat::Depth32Float,
                msaa_samples: 1,
                surface_format: wgpu::TextureFormat::Bgra8UnormSrgb,
                hdr_format: HDR_TEXTURE_FORMAT,
            };
            let mut ctx = GraphBuilderContext::new(&mut graph, &config, 0);
            let outputs = feature.add_to_graph(
                &mut ctx, snapshot, color, depth, data, data, data, data, data, data, data,
            );
            let root = match demand {
                #[cfg(feature = "debug_view")]
                RootDemand::TraceDiagnostic => outputs
                    .raw_diagnostic
                    .expect("trace diagnostic output must exist"),
                #[cfg(feature = "debug_view")]
                RootDemand::Resolved => outputs.clean_reflection,
                RootDemand::Merged => outputs.merged_color,
            };
            add_test_root(&mut graph, root);

            graph.compile_topology();
            let live: Vec<_> = graph
                .storage
                .execution_queue
                .iter()
                .map(|&pass_index| graph.storage.passes[pass_index].name)
                .collect();
            assert_eq!(live, expected_live, "{name} root live chain");

            graph
                .commit_histories_for_test(&mut histories)
                .expect("SSR test history publication must succeed");
            let followup = histories.plan_set(
                snapshot.history.commit.set_id,
                snapshot.history.next.map(|texture| texture.desc),
                2,
                false,
            );
            assert_eq!(
                followup.valid, expected_history_valid,
                "{name} root history publication",
            );

            graph.finish();
            assert!(feature.raw.pipelines.is_empty());
            assert!(feature.raw.layout.is_none());
            assert!(feature.temporal.pipeline_id.is_none());
            assert!(feature.temporal.layout.is_none());
            assert!(feature.spatial.pipeline_id.is_none());
            assert!(feature.spatial.layout.is_none());
            assert!(feature.merge.pipeline_id.is_none());
            assert!(feature.merge.layout.is_none());
        }

        let mut feature = SsrFeature::new();
        let mut histories = HistoryRegistry::new();
        let settings = SsrSettings::default();
        let camera_a = camera(10);
        let camera_b = camera(11);

        let mut previous = [None, None];
        for serial in 1..=4 {
            for (index, camera) in [&camera_a, &camera_b].into_iter().enumerate() {
                let global_frame = 100 + serial * 2 + index as u64;
                let snapshot = feature.extract(
                    &mut histories,
                    1,
                    camera,
                    serial,
                    &settings.uniforms,
                    (1280, 720),
                    global_frame,
                    global_frame as u32,
                    false,
                    GlobalStateKey::new(1, 1),
                );
                assert_eq!(snapshot.uniforms.frame_params.x, serial as u32);
                assert_eq!(snapshot.history.valid, serial > 1);
                if let Some(previous) = previous[index] {
                    assert_eq!(snapshot.history.previous[0].id, previous);
                }
                previous[index] = Some(snapshot.history.next[0].id);
                commit(&mut histories, &snapshot);
            }
            assert_ne!(previous[0], previous[1]);
        }
    }
}
