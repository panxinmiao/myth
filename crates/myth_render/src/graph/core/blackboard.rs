//! Graph Blackboard & Custom Pass Hooks
//!
//! The [`GraphBlackboard`] is a lightweight, pass-by-value **cursor** over
//! well-known resource slots from the current frame's render graph.  External
//! code (e.g. UI plugins) receives a copy, wires its passes, and returns an
//! updated copy — there is no shared mutable state.
//!
//! [`CustomPassHook`] is a builder-time callback that lets external code
//! inject arbitrary [`PassNode`](crate::graph::core::PassNode)s into the graph
//! at a chosen stage.

use super::types::{BufferNodeId, TextureNodeId};

/// Well-known resource slots published by the engine's graph builder.
///
/// This is a **value type** (`Copy + Clone`).  Hooks receive the blackboard
/// by value, modify the slots they care about, and return a fresh copy.
/// The Rust compiler enforces that every hook path returns a blackboard;
/// forgetting to do so is a compile-time error. Stage-specific availability
/// and pairing rules still form part of the runtime contract below.
/// Optional fields describe the resource's **current availability**; they are
/// not patch sentinels. Return the incoming `Some(id)` (normally via struct
/// update syntax) to keep a resource, and return `None` to withdraw it from
/// subsequent hooks and stages.
///
/// # Fields
///
/// | Slot | Semantic | Typical consumer |
/// |------|----------|------------------|
/// | `scene_color` | Current scene colour (HDR before HighFidelity post-FX; LDR after post-FX and in BasicForward) | Custom post-FX |
/// | `scene_depth` | Newest sampleable scene depth (reverse-Z) | Depth-aware FX |
/// | `scene_hiz` | Hi-Z built from the exact published `scene_depth`, when available | Hierarchical screen-space ray tracing |
/// | `environment_base_cube` | Scene environment cube before prefiltering | Custom reflections / sky lighting |
/// | `environment_pmrem` | Prefiltered scene environment cube | Custom image-based lighting |
/// | `environment_pmrem_max_mip_level` | Max LOD of `environment_pmrem` | Roughness-to-LOD mapping |
/// | `atmosphere_transmittance` | Atmosphere transmittance LUT | Custom lit composites |
/// | `atmosphere_bake_params` | Atmosphere bake uniform buffer | Custom lit composites |
/// | `surface_out` | Current presentation output (windowed swap chain or headless target) | UI overlay |
#[derive(Clone, Copy)]
pub struct GraphBlackboard {
    /// Current scene-colour render target.
    ///
    /// This is HDR at the HighFidelity `BeforePostProcess` boundary and LDR at
    /// `AfterPostProcess`. BasicForward is LDR at both boundaries because it
    /// has no separate post-processing chain. The engine initially publishes
    /// `Some` on both paths, and the complete `BeforePostProcess` hook chain
    /// must finish with `Some` because built-in post-processing/presentation
    /// consumes the result. A temporary `None` is visible to the next hook; it
    /// never means “keep the previous colour”.
    pub scene_color: Option<TextureNodeId>,
    /// Newest sampleable scene depth (reverse-Z).
    ///
    /// In a single-sample frame this advances with late scene-depth writers.
    /// With hardware MSAA, the late depth attachment is multisampled and not
    /// exposed through this sampled-texture slot, so this remains the
    /// canonical single-sample Prepass depth. BasicForward does not publish
    /// its internal depth attachment, so this starts as `None` on that path.
    /// Returning `None` explicitly withdraws the published depth; the engine
    /// does not restore an older ID after the hook stage.
    pub scene_depth: Option<TextureNodeId>,
    /// Reverse-Z Hi-Z pyramid storing the maximum depth per mip texel.
    /// The base texture may be padded beyond the viewport to preserve complete
    /// power-of-two cells. Integer pixel/mip coordinates stay unchanged;
    /// normalized viewport UVs need a viewport / texture-extent scale.
    ///
    /// The engine publishes this only when it was built from the exact logical
    /// version in `scene_depth`. A hook that replaces `scene_depth` is likewise
    /// responsible for replacing or clearing this paired slot. The composer
    /// defensively clears an inherited Hi-Z when depth is cleared or advanced;
    /// a newly returned depth/Hi-Z pair remains the hook's responsibility.
    pub scene_hiz: Option<TextureNodeId>,
    /// Optional scene environment cube before PMREM prefiltering.
    ///
    /// This is the logical RDG resource, not a retained physical view. Reading
    /// it from a custom pass keeps same-frame environment producers ordered
    /// and lets DPE remove them when no live pass consumes the result.
    pub environment_base_cube: Option<TextureNodeId>,
    /// Optional prefiltered scene environment cube used for image-based
    /// lighting. This may refer to either a previously published cache entry
    /// or a same-frame persistent-cache writer.
    pub environment_pmrem: Option<TextureNodeId>,
    /// Maximum valid mip level of `environment_pmrem`. `Some(0.0)` describes
    /// a valid 1×1 PMREM; availability must not be inferred from the value.
    pub environment_pmrem_max_mip_level: Option<f32>,
    /// Optional atmosphere transmittance LUT for custom passes that need the
    /// same celestial-light attenuation as the main lighting path.
    pub atmosphere_transmittance: Option<TextureNodeId>,
    /// Optional procedural-sky bake parameters paired with the transmittance
    /// LUT. Falls back to the renderer default when unavailable.
    pub atmosphere_bake_params: Option<BufferNodeId>,
    /// Current presentation output target: a windowed swap-chain image or a
    /// headless offscreen target. UI and overlays should write here from
    /// `AfterPostProcess`. A `BeforePostProcess` hook should replace
    /// `scene_color`; `FrameComposer` retains authority over the later
    /// presentation target, so a `surface_out` returned from that earlier
    /// stage is not carried across Present.
    pub surface_out: TextureNodeId,
}

/// Injection stage for custom pass hooks.
///
/// Determines **when** in the pipeline the hook's passes are wired.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HookStage {
    /// HighFidelity, single-sample only: after the native prepass/SSAO and the
    /// HDR background clear, before main opaque color. Returned color and depth
    /// must remain present and retain their frame extent/format/sample count.
    /// Native prepass auxiliary attachments are preserved; this hook does not
    /// replace their normal, velocity or feature-ID semantics.
    /// Depth is the native raster grid (jittered under TAA). This early stage
    /// cannot request the later post-TAA output-grid depth publication.
    BeforeOpaque,
    /// HighFidelity only: after opaque/marker rendering and before native
    /// transmission and transparent draws. The cursor exposes current HDR
    /// colour and depth so depth-tested effects can precede transparent surfaces.
    BeforeTransparent,
    /// HighFidelity, single-sample only: draw native transparent commands below
    /// this signed sort-depth cutoff, invoke the hook, then continue the queue.
    /// The native key combines camera view Z with material transparent sort bias;
    /// draws at the cutoff belong to the following segment. Multiple cutoffs run
    /// in ascending order, preserving the queue's order within every segment.
    AfterTransparentDepth(i32),
    /// After scene rendering, before post-processing (Bloom, ToneMap, FXAA).
    /// BasicForward invokes this after `SimpleForward` and before capture or
    /// presentation even though it has no built-in post-processing passes.
    /// Cross-path hooks must therefore tolerate unavailable depth and Hi-Z.
    BeforePostProcess,
    /// After the scene has reached the latest `surface_out` and built-in
    /// terminal overlays have been wired, but before graph submission and, on
    /// a windowed target, the swap-chain present operation. UI and custom
    /// overlays should mutate `surface_out` here. The one-shot final-LDR frame
    /// capture branch is wired earlier and therefore does not include passes
    /// injected at this stage.
    AfterPostProcess,
}

/// Depth coverage requested by a custom pass. Existing hooks default to
/// `OutputGrid` so their post-TAA occlusion stays compatible.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HookDepthRequirement {
    /// The hook does not read scene depth. It can avoid post-TAA depth work.
    None,
    /// BeforeOpaque only: this hook draws ordinary depth-writing opaque
    /// surfaces. Its depth attachment may initially contain just the far clear
    /// and previous early draws; it does not require the native scene prefilled.
    OpaqueDepthAttachment,
    /// Scene depth matching the unjittered output grid after TAA.
    #[default]
    OutputGrid,
}

/// A one-shot, builder-time callback that injects passes into one frame's
/// render graph.
///
/// The closure **consumes** the current [`GraphBlackboard`] and **returns**
/// a potentially updated copy.  This pure-functional signature ensures that
/// the caller cannot silently forget to propagate modified resource slots
/// — the Rust type system makes omission a compile-time error.
/// The hook is consumed when its selected stage is built, so it may move
/// frame-scoped state into graph nodes. Hooks participate only in graph
/// construction; compilation remains owned by `FrameComposer` so later hooks
/// and renderer passes cannot be excluded from the topology.
///
/// # Example
///
/// ```rust,ignore
/// let ui_pass = &mut ui_pass;
/// composer
///     .add_custom_pass(HookStage::AfterPostProcess, move |graph, cursor| {
///         let new_surface = graph.add_pass("UI_Pass", |builder| {
///             let exported = builder.mutate_texture(cursor.surface_out, "Surface_With_UI");
///             let ui_node = UiPassNode { pass: ui_pass, target_tex: exported };
///             (ui_node, exported)
///         });
///         GraphBlackboard { surface_out: new_surface, ..cursor }
///     })
///     .render();
/// ```
pub type CustomPassHook<'frame> = Box<
    dyn FnOnce(&mut super::graph::RenderGraph<'frame>, GraphBlackboard) -> GraphBlackboard + 'frame,
>;
