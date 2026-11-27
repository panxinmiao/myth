//! SSSS Feature + Ephemeral PassNodes (Flattened)
//!
//! - **`SsssFeature`** (long-lived): owns the lazily-created shared layout,
//!   profiles storage buffer, and the L1 pipeline state for both blur passes.
//! - **`SsssHorizontalNode`** / **`SsssVerticalNode`** (ephemeral per-frame):
//!   two independent RDG passes created by `SsssFeature::add_to_graph()`.
//!   Each live node ensures only its own persistent resources during deferred
//!   prepare, then builds its per-frame transient bind group.
//!
//! Implements a separable Gaussian blur for SSS materials identified via
//! a **data-driven soft mask**: the `Feature_ID` colour attachment written
//! by the Prepass carries per-pixel `sss_id` / `ssr_id`.  The shader reads
//! this texture and performs an early-out for non-SSS pixels, replacing the
//! former hardware stencil test with zero cross-platform compatibility cost.
//!
//! # Data Flow (explicit wiring)
//!
//! ```text
//!  Opaque                            SsssPassNode
//!       |                 +-----------------------------------+
//! color_in  ------------>|  H Sub-Pass: Horizontal blur      |---> temp_blur
//! normal_in ----+------->|                                   |         |
//! depth_in  ----|        |  V Sub-Pass: Vertical blur        |<--------+
//! feature_id ---|        |  (writes back to color_in         |
//! specular_tex -+        |   in-place)                       |---> color_in
//!                        +-----------------------------------+
//! ```
//!
//! # Integration
//!
//! Must come **after** `OpaquePass` and **before** the Skybox/MSAA-Sync
//! stage in the `HighFidelity` render path.  The Feature only calls
//! `add_to_graph` when SSS is enabled — zero cost when disabled.
//!
//! # GPU Resources
//!
//! - **Profiles StorageBuffer**: 256 x `SssProfileData` (4 KiB).
//!   Uploaded from the view's captured profiles when the submitted revision changes.
//! - **temp_blur TransientTexture**: `Rgba16Float`, same size as scene colour.

use crate::core::binding::PreparedBindGroupId;
use crate::core::gpu::binding_layout::{depth_texture_2d, sampler, storage_buffer, texture_2d};
use crate::core::gpu::{CommonSampler, Tracked};
use crate::graph::composer::GraphBuilderContext;
use crate::graph::core::{
    ExecuteContext, FrameArena, PassNode, PrepareContext, RenderTargetOps, TextureDesc,
    TextureNodeId,
};
use crate::pipeline::{
    ColorTargetKey, FullscreenPipelineKey, RenderPipelineId, ShaderCompilationOptions, ShaderSource,
};
use myth_resources::ssss::{SssProfileData, SssRegistry};
use parking_lot::{Mutex, RwLock};
use std::mem::size_of;
use std::sync::{Arc, OnceLock};

// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// Feature (long-lived, stored in RenderFeatures)
// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

#[derive(Clone, Copy)]
pub struct SsssSnapshot<'a> {
    registry_owner: &'a Arc<RwLock<SssRegistry>>,
    registry_version: u64,
    profiles: &'a [SssProfileData; 256],
}

/// Profiles frozen together with the view. The owner identifies the source of
/// the revision in the GPU upload cache and is never read during rendering.
pub(crate) struct CapturedSssProfiles {
    owner: Arc<RwLock<SssRegistry>>,
    version: u64,
    profiles: [SssProfileData; 256],
}

impl CapturedSssProfiles {
    pub(crate) fn capture(owner: &Arc<RwLock<SssRegistry>>) -> Self {
        let registry = owner.read();
        Self {
            owner: Arc::clone(owner),
            version: registry.version,
            profiles: registry.buffer_data,
        }
    }

    pub(crate) fn as_snapshot(&self) -> SsssSnapshot<'_> {
        SsssSnapshot {
            registry_owner: &self.owner,
            registry_version: self.version,
            profiles: &self.profiles,
        }
    }
}

/// Long-lived SSSS feature. CPU extraction remains lightweight; persistent GPU
/// resources are initialized only by live nodes after DPE and reused across
/// frames while their L1 keys remain unchanged.
pub struct SsssFeature {
    shared: SsssSharedResources,
    horizontal: SsssPipelineResources,
    vertical: SsssPipelineResources,
}

/// Persistent resources shared by both blur directions.
struct SsssSharedResources {
    bind_group_layout: OnceLock<Tracked<wgpu::BindGroupLayout>>,
    profiles_buffer: OnceLock<Tracked<wgpu::Buffer>>,
    last_submitted_registry: Mutex<Option<SubmittedRegistry>>,
}

/// Keeping the owner alive prevents allocator address reuse from making a
/// different registry with the same version look like the submitted source.
struct SubmittedRegistry {
    owner: Arc<RwLock<SssRegistry>>,
    version: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SsssPipelineL1Key {
    output_format: wgpu::TextureFormat,
    vertical: bool,
}

/// Per-node persistent pipeline state. The two instances are physically
/// partitioned so both graph nodes can hold independent mutable borrows.
#[derive(Default)]
struct SsssPipelineResources {
    l1_key: Option<SsssPipelineL1Key>,
    pipeline_id: Option<RenderPipelineId>,
}

impl Default for SsssFeature {
    fn default() -> Self {
        Self::new()
    }
}

impl SsssFeature {
    #[must_use]
    pub fn new() -> Self {
        Self {
            shared: SsssSharedResources {
                bind_group_layout: OnceLock::new(),
                profiles_buffer: OnceLock::new(),
                last_submitted_registry: Mutex::new(None),
            },
            horizontal: SsssPipelineResources::default(),
            vertical: SsssPipelineResources::default(),
        }
    }

    /// Capture the current registry into frame-local POD storage. This performs
    /// no WGPU work and does not retain per-frame snapshot state on the feature.
    pub fn extract<'a>(
        &self,
        arena: &'a FrameArena,
        registry_owner: &'a Arc<RwLock<SssRegistry>>,
    ) -> SsssSnapshot<'a> {
        let registry = registry_owner.read();
        SsssSnapshot {
            registry_owner,
            registry_version: registry.version,
            profiles: arena.alloc(registry.buffer_data),
        }
    }

    /// Build the ephemeral pass nodes and insert them into the graph as
    /// two independent RDG passes within an `"SSSS_System"` group.
    ///
    /// All inputs are explicitly wired — no blackboard lookups.
    /// The pass modifies `scene_color` in-place (read + write via alias).
    ///
    /// # Flattened Pass Chain
    ///
    /// 1. **SSSS_Blur_H** — horizontal scatter: `scene_color` → `temp_blur`
    /// 2. **SSSS_Blur_V** — vertical scatter: `temp_blur` → `scene_color` alias
    pub fn add_to_graph<'a>(
        &'a mut self,
        ctx: &mut GraphBuilderContext<'a, '_>,
        snapshot: SsssSnapshot<'a>,
        scene_color: TextureNodeId,
        scene_depth: TextureNodeId,
        scene_normals: TextureNodeId,
        feature_id: TextureNodeId,
        specular_tex: TextureNodeId,
    ) -> TextureNodeId {
        let shared = &self.shared;
        let horizontal = &mut self.horizontal;
        let vertical = &mut self.vertical;

        ctx.with_group("SSSS_System", |ctx| {
            // ─── Pass 1: Horizontal blur ───────────────────────────
            let fc = ctx.frame_config;
            let (w, h) = (fc.width, fc.height);
            let hdr_format = fc.hdr_format;
            let temp_desc = TextureDesc::new_2d(
                w,
                h,
                hdr_format,
                wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            );

            let temp_blur: TextureNodeId = ctx.graph.add_pass("SSSS_Blur_H", |builder| {
                builder.read_texture(scene_color);
                builder.read_texture(scene_depth);
                builder.read_texture(scene_normals);
                builder.read_texture(feature_id);
                builder.read_texture(specular_tex);
                let out = builder.create_texture("SSSS_Temp", temp_desc);
                let node = SsssHorizontalNode {
                    shared,
                    resources: horizontal,
                    snapshot,
                    output_format: hdr_format,
                    scene_color_in: scene_color,
                    temp_blur: out,
                    depth_in: scene_depth,
                    normal_in: scene_normals,
                    feature_id,
                    specular_tex,
                    pipeline_id: None,
                    bind_group: None,
                };
                (node, out)
            });

            // ─── Pass 2: Vertical blur ─────────────────────────────
            let ssss_out: TextureNodeId = ctx.graph.add_pass("SSSS_Blur_V", |builder| {
                builder.read_texture(temp_blur);
                builder.read_texture(scene_depth);
                builder.read_texture(scene_normals);
                builder.read_texture(feature_id);
                builder.read_texture(specular_tex);
                let out = builder.mutate_texture(scene_color, "Scene_Color_SSSS");
                let node = SsssVerticalNode {
                    shared,
                    resources: vertical,
                    output_format: hdr_format,
                    scene_color_out: out,
                    temp_blur,
                    depth_in: scene_depth,
                    normal_in: scene_normals,
                    feature_id,
                    specular_tex,
                    pipeline_id: None,
                    bind_group: None,
                };
                (node, out)
            });

            ssss_out
        })
    }
}

impl SsssSharedResources {
    fn profiles_need_upload(
        &self,
        registry_owner: &Arc<RwLock<SssRegistry>>,
        registry_version: u64,
    ) -> bool {
        self.last_submitted_registry
            .lock()
            .as_ref()
            .is_none_or(|submitted| {
                !Arc::ptr_eq(&submitted.owner, registry_owner)
                    || submitted.version != registry_version
            })
    }

    fn mark_profiles_submitted(
        &self,
        registry_owner: &Arc<RwLock<SssRegistry>>,
        registry_version: u64,
    ) {
        let mut submitted = self.last_submitted_registry.lock();
        if let Some(submitted) = submitted.as_mut()
            && Arc::ptr_eq(&submitted.owner, registry_owner)
        {
            submitted.version = registry_version;
        } else {
            *submitted = Some(SubmittedRegistry {
                owner: Arc::clone(registry_owner),
                version: registry_version,
            });
        }
    }

    /// Ensure the shared cross-frame resources exist and that dynamic profile
    /// contents match the snapshot observed by this live graph.
    fn ensure_resources(&self, ctx: &PrepareContext<'_>, snapshot: SsssSnapshot<'_>) {
        self.bind_group_layout
            .get_or_init(|| Tracked::new(create_bind_group_layout(ctx.device)));

        let profiles_buffer = self.profiles_buffer.get_or_init(|| {
            Tracked::new(ctx.device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("SSS Profiles Buffer"),
                size: (256 * size_of::<SssProfileData>()) as wgpu::BufferAddress,
                usage: wgpu::BufferUsages::STORAGE | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }))
        });

        if self.profiles_need_upload(snapshot.registry_owner, snapshot.registry_version) {
            ctx.queue_writes.write_unmanaged_buffer(
                profiles_buffer,
                0,
                bytemuck::cast_slice(snapshot.profiles),
            );
        }
    }

    fn bind_group_layout(&self) -> &Tracked<wgpu::BindGroupLayout> {
        self.bind_group_layout
            .get()
            .expect("SSSS shared layout must be prepared by the horizontal node")
    }

    fn profiles_buffer(&self) -> &Tracked<wgpu::Buffer> {
        self.profiles_buffer
            .get()
            .expect("SSSS profiles buffer must be prepared by the horizontal node")
    }
}

impl SsssPipelineResources {
    /// Ensure the cross-frame pipeline exists for `expected_key`.
    ///
    /// The L1 comparison happens before shader compilation and L2 pipeline
    /// cache access, so stable frames pay only an equality check.
    fn ensure_resources(
        &mut self,
        ctx: &mut PrepareContext<'_>,
        bind_group_layout: &Tracked<wgpu::BindGroupLayout>,
        expected_key: SsssPipelineL1Key,
    ) -> RenderPipelineId {
        if self.l1_key == Some(expected_key) {
            return self
                .pipeline_id
                .expect("SSSS L1 key without a prepared pipeline");
        }

        let pipeline_id = create_pipeline(ctx, bind_group_layout, expected_key);
        self.l1_key = Some(expected_key);
        self.pipeline_id = Some(pipeline_id);
        pipeline_id
    }
}

fn create_bind_group_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("SSSS Bind Group Layout"),
        entries: &[
            texture_2d(
                0,
                wgpu::ShaderStages::FRAGMENT,
                wgpu::TextureSampleType::Float { filterable: true },
            ),
            texture_2d(
                1,
                wgpu::ShaderStages::FRAGMENT,
                wgpu::TextureSampleType::Float { filterable: false },
            ),
            depth_texture_2d(2, wgpu::ShaderStages::FRAGMENT),
            storage_buffer(3, wgpu::ShaderStages::FRAGMENT, true),
            sampler(
                4,
                wgpu::ShaderStages::FRAGMENT,
                wgpu::SamplerBindingType::Filtering,
            ),
            texture_2d(
                5,
                wgpu::ShaderStages::FRAGMENT,
                wgpu::TextureSampleType::Uint,
            ),
            texture_2d(
                6,
                wgpu::ShaderStages::FRAGMENT,
                wgpu::TextureSampleType::Float { filterable: true },
            ),
        ],
    })
}

fn create_pipeline(
    ctx: &mut PrepareContext<'_>,
    bind_group_layout: &Tracked<wgpu::BindGroupLayout>,
    l1_key: SsssPipelineL1Key,
) -> RenderPipelineId {
    let mut options = ShaderCompilationOptions::default();
    if l1_key.vertical {
        options.add_define("SSSS_VERTICAL_PASS", "1");
    }

    let (shader, shader_hash) = ctx.shader_manager.get_or_compile(
        ctx.device,
        ShaderSource::File("entry/features/ssss/blur"),
        &options,
    );

    let color_target = ColorTargetKey::from(wgpu::ColorTargetState {
        format: l1_key.output_format,
        blend: Some(wgpu::BlendState::REPLACE),
        write_mask: wgpu::ColorWrites::ALL,
    });
    let key =
        FullscreenPipelineKey::fullscreen(shader_hash, smallvec::smallvec![color_target], None);

    if let Some(id) = ctx.pipeline_cache.get_fullscreen_pipeline_id(&key) {
        return id;
    }

    let raw_layout: &wgpu::BindGroupLayout = bind_group_layout;
    let pipeline_layout = ctx
        .device
        .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some(if l1_key.vertical {
                "SSSS Vertical Pipeline Layout"
            } else {
                "SSSS Horizontal Pipeline Layout"
            }),
            bind_group_layouts: &[Some(raw_layout)],
            immediate_size: 0,
        });
    let label = if l1_key.vertical {
        "SSSS Vertical Pipeline"
    } else {
        "SSSS Horizontal Pipeline"
    };
    let id = ctx.pipeline_cache.get_or_create_fullscreen(
        ctx.device,
        shader,
        &pipeline_layout,
        &key,
        label,
    );
    ctx.pipeline_cache
        .register_render_layouts(id, smallvec::smallvec![bind_group_layout.clone()]);
    id
}

// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// Pass 1: SsssHorizontalNode (ephemeral, created per frame)
// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

/// Ephemeral per-frame node for the horizontal SSS scatter pass.
///
/// Reads scene colour and writes to the scratch `temp_blur` texture.
/// Non-SSS pixels are skipped via shader early-out on `Feature_ID`.
struct SsssHorizontalNode<'a> {
    shared: &'a SsssSharedResources,
    resources: &'a mut SsssPipelineResources,
    snapshot: SsssSnapshot<'a>,
    output_format: wgpu::TextureFormat,
    scene_color_in: TextureNodeId,
    temp_blur: TextureNodeId,
    depth_in: TextureNodeId,
    normal_in: TextureNodeId,
    feature_id: TextureNodeId,
    specular_tex: TextureNodeId,

    pipeline_id: Option<RenderPipelineId>,
    bind_group: Option<PreparedBindGroupId>,
}

impl<'a> PassNode<'a> for SsssHorizontalNode<'a> {
    fn prepare(&mut self, ctx: &mut PrepareContext<'a>) {
        self.shared.ensure_resources(ctx, self.snapshot);
        let bind_group_layout = self.shared.bind_group_layout();
        let profiles_buffer = self.shared.profiles_buffer();
        self.pipeline_id = Some(self.resources.ensure_resources(
            ctx,
            bind_group_layout,
            SsssPipelineL1Key {
                output_format: self.output_format,
                vertical: false,
            },
        ));
        self.bind_group = Some(
            crate::myth_bind_group!(ctx, bind_group_layout, Some("SSSS Horizontal Bind Group"), [
                0 => self.scene_color_in,
                1 => self.normal_in,
                2 => self.depth_in,
                3 => profiles_buffer,
                4 => CommonSampler::LinearClamp,
                5 => self.feature_id,
                6 => self.specular_tex,
            ]),
        );
    }

    fn execute(&self, ctx: &ExecuteContext, encoder: &mut wgpu::CommandEncoder) {
        let rtt = ctx.get_color_attachment(
            self.temp_blur,
            RenderTargetOps::Clear(wgpu::Color::TRANSPARENT),
            None,
        );

        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("SSSS Horizontal"),
            color_attachments: &[rtt],
            depth_stencil_attachment: None,
            ..Default::default()
        });

        rpass.set_pipeline(
            ctx.pipeline_cache.get_render_pipeline(
                self.pipeline_id
                    .expect("SSSS horizontal pipeline not prepared"),
            ),
        );
        let bind_group = ctx.resolve_prepared_bind_group(
            self.bind_group
                .expect("SSSS horizontal bind group not prepared"),
        );
        rpass.set_bind_group(0, bind_group, &[]);
        rpass.draw(0..3, 0..1);
    }

    fn after_submit(&mut self) {
        self.shared
            .mark_profiles_submitted(self.snapshot.registry_owner, self.snapshot.registry_version);
    }
}

// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
// Pass 2: SsssVerticalNode (ephemeral, created per frame)
// ━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

/// Ephemeral per-frame node for the vertical SSS scatter pass.
///
/// Reads the `temp_blur` scratch texture and writes back to the scene colour
/// alias (via `mutate_texture`).  Non-SSS pixels pass through unchanged
/// thanks to the shader soft-mask on `Feature_ID`.
struct SsssVerticalNode<'a> {
    shared: &'a SsssSharedResources,
    resources: &'a mut SsssPipelineResources,
    output_format: wgpu::TextureFormat,
    scene_color_out: TextureNodeId,
    temp_blur: TextureNodeId,
    depth_in: TextureNodeId,
    normal_in: TextureNodeId,
    feature_id: TextureNodeId,
    specular_tex: TextureNodeId,

    pipeline_id: Option<RenderPipelineId>,
    bind_group: Option<PreparedBindGroupId>,
}

impl<'a> PassNode<'a> for SsssVerticalNode<'a> {
    fn prepare(&mut self, ctx: &mut PrepareContext<'a>) {
        // The vertical pass reads the horizontal pass's transient output, so
        // RDG topological order guarantees shared preparation has completed.
        let bind_group_layout = self.shared.bind_group_layout();
        let profiles_buffer = self.shared.profiles_buffer();
        self.pipeline_id = Some(self.resources.ensure_resources(
            ctx,
            bind_group_layout,
            SsssPipelineL1Key {
                output_format: self.output_format,
                vertical: true,
            },
        ));
        self.bind_group = Some(
            crate::myth_bind_group!(ctx, bind_group_layout, Some("SSSS Vertical Bind Group"), [
                0 => self.temp_blur,
                1 => self.normal_in,
                2 => self.depth_in,
                3 => profiles_buffer,
                4 => CommonSampler::LinearClamp,
                5 => self.feature_id,
                6 => self.specular_tex,
            ]),
        );
    }

    fn execute(&self, ctx: &ExecuteContext, encoder: &mut wgpu::CommandEncoder) {
        let rtt = ctx.get_color_attachment(self.scene_color_out, RenderTargetOps::Load, None);

        let mut rpass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("SSSS Vertical"),
            color_attachments: &[rtt],
            depth_stencil_attachment: None,
            ..Default::default()
        });

        rpass.set_pipeline(
            ctx.pipeline_cache.get_render_pipeline(
                self.pipeline_id
                    .expect("SSSS vertical pipeline not prepared"),
            ),
        );
        let bind_group = ctx.resolve_prepared_bind_group(
            self.bind_group
                .expect("SSSS vertical bind group not prepared"),
        );
        rpass.set_bind_group(0, bind_group, &[]);
        rpass.draw(0..3, 0..1);
    }
}

#[cfg(test)]
mod tests {
    use super::{SsssFeature, SsssSharedResources};
    use crate::graph::core::FrameArena;
    use myth_resources::ssss::SssRegistry;
    use parking_lot::{Mutex, RwLock};
    use std::sync::{Arc, OnceLock};

    fn shared() -> SsssSharedResources {
        SsssSharedResources {
            bind_group_layout: OnceLock::new(),
            profiles_buffer: OnceLock::new(),
            last_submitted_registry: Mutex::new(None),
        }
    }

    #[test]
    fn profile_version_advances_only_at_submission() {
        let shared = shared();
        let owner = Arc::new(RwLock::new(SssRegistry::new()));
        assert!(shared.profiles_need_upload(&owner, 1));

        // An aborted prepare does not acknowledge the staged profile bytes.
        assert!(shared.profiles_need_upload(&owner, 1));

        shared.mark_profiles_submitted(&owner, 1);
        assert!(!shared.profiles_need_upload(&owner, 1));
        assert!(shared.profiles_need_upload(&owner, 2));
    }

    #[test]
    fn equal_versions_from_different_registries_require_upload() {
        let feature = SsssFeature::new();
        let arena = FrameArena::new();
        let first = Arc::new(RwLock::new(SssRegistry::new()));
        let second = Arc::new(RwLock::new(SssRegistry::new()));
        second.write().buffer_data[1].scatter_radius = 8.0;
        let first_snapshot = feature.extract(&arena, &first);
        let second_snapshot = feature.extract(&arena, &second);
        assert_eq!(
            first_snapshot.registry_version,
            second_snapshot.registry_version
        );
        assert_ne!(first_snapshot.profiles[1], second_snapshot.profiles[1]);
        feature.shared.mark_profiles_submitted(
            first_snapshot.registry_owner,
            first_snapshot.registry_version,
        );
        assert!(feature.shared.profiles_need_upload(
            second_snapshot.registry_owner,
            second_snapshot.registry_version,
        ));

        // Merely extracting/abandoning the replacement preserves the old
        // submission, and warm submissions retain only one owner reference.
        assert!(
            !feature
                .shared
                .profiles_need_upload(&first, first_snapshot.registry_version)
        );
        assert_eq!(Arc::strong_count(&first), 2);
        feature
            .shared
            .mark_profiles_submitted(&first, first_snapshot.registry_version);
        assert_eq!(Arc::strong_count(&first), 2);
        feature.shared.mark_profiles_submitted(
            second_snapshot.registry_owner,
            second_snapshot.registry_version,
        );
        assert_eq!(Arc::strong_count(&first), 1);
        assert!(
            !feature
                .shared
                .profiles_need_upload(&second, second_snapshot.registry_version)
        );
        assert!(
            feature
                .shared
                .profiles_need_upload(&first, first_snapshot.registry_version)
        );
    }

    #[test]
    fn submitted_registry_owner_is_retained_until_replacement() {
        let shared = shared();
        let first = Arc::new(RwLock::new(SssRegistry::new()));
        let weak_first = Arc::downgrade(&first);
        shared.mark_profiles_submitted(&first, 1);
        drop(first);
        assert!(weak_first.upgrade().is_some());
        let second = Arc::new(RwLock::new(SssRegistry::new()));
        shared.mark_profiles_submitted(&second, 1);
        assert!(weak_first.upgrade().is_none());
    }
}
