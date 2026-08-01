//! Renderer Settings & Render Path Configuration
//!
//! This module defines the rendering pipeline configuration for the engine,
//! split into two structs with distinct lifecycles:
//!
//! - [`RendererInitConfig`] — **Static, init-only** parameters that determine
//!   how the GPU device and core resources are created. Consumed once during
//!   [`Renderer::init`] and immutable afterwards.
//! - [`RendererSettings`] — **Dynamic, runtime-mutable** parameters that
//!   control pipeline topology, presentation, and quality knobs. Can be
//!   replaced at any time via [`Renderer::update_settings`].
//!
//! [`RenderPath`] determines the pipeline **topology** (which passes are
//! assembled, whether HDR targets are used, etc.), while anti-aliasing is
//! configured per-camera via the unified [`AntiAliasingMode`] enum.
//!
//! # Quick Start
//!
//! ```rust,ignore
//! use myth::render::{RendererInitConfig, RendererSettings, RenderPath};
//!
//! // Default init config (auto-detect backend, high-perf GPU)
//! let init_config = RendererInitConfig::default();
//!
//! // Runtime settings: HighFidelity + VSync off
//! let settings = RendererSettings {
//!     path: RenderPath::HighFidelity,
//!     vsync: false,
//!     ..Default::default()
//! };
//!
//! App::new()
//!     .with_init_config(init_config)
//!     .with_settings(settings)
//!     .run::<MyApp>()?;
//! ```

// Re-export AntiAliasingMode from myth_resources so downstream code can
// reference it via `myth_render::settings::AntiAliasingMode`.
pub use myth_resources::AntiAliasingMode;

// ---------------------------------------------------------------------------
// RenderPath
// ---------------------------------------------------------------------------

/// Determines the pipeline **topology** — which render passes are assembled,
/// whether HDR intermediates are allocated, and which post-processing chain
/// is available.
///
/// Anti-aliasing is configured **independently** via
/// [`RendererSettings::aa_mode`], keeping rasterization state orthogonal
/// to topology selection.
///
/// # Path Comparison
///
/// | Capability              | `BasicForward`    | `HighFidelity`          |
/// |-------------------------|-------------------|-------------------------|
/// | Hardware MSAA           | ✅ (configurable) | ✅ (configurable)       |
/// | HDR render targets      | ❌                | ✅                      |
/// | Bloom                   | ❌                | ✅                      |
/// | Tone Mapping            | ❌                | ✅                      |
/// | FXAA (post-process AA)  | ❌                | ✅                      |
/// | TAA                     | ❌                | ✅                      |
/// | Depth-Normal Prepass    | ❌                | ✅ (auto-skipped w/ MSAA)|
/// | SSAO                    | ❌                | ✅                      |
/// | SSSS                    | ❌                | ✅                      |
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub enum RenderPath {
    /// Lightweight forward rendering pipeline.
    ///
    /// Renders the scene directly to the surface (or an LDR intermediate when
    /// MSAA is active). No HDR render targets, no bloom, no tone mapping.
    ///
    /// Best suited for:
    /// - Low-end / mobile devices
    /// - Simple 3D or 2D/UI scenes that do not need advanced lighting
    /// - Scenarios where hardware MSAA is preferred over post-process AA
    BasicForward,

    /// High-fidelity hybrid rendering pipeline.
    ///
    /// Uses HDR floating-point render targets and a full post-processing chain
    /// (Bloom → Tone Mapping → FXAA / TAA).  When MSAA is enabled via
    /// [`AntiAliasingMode::MSAA`], scene-drawing passes render into
    /// multi-sampled intermediates that are resolved at the appropriate
    /// pipeline stages.
    ///
    /// Includes Depth-Normal Prepass (auto-managed), SSAO, SSSS, and TAA.
    ///
    /// Best suited for:
    /// - Desktop / high-end mobile with modern GPUs
    /// - PBR scenes requiring physically-correct lighting and effects
    /// - Any application that benefits from bloom, tone mapping, or SSAO
    HighFidelity,
}

impl Default for RenderPath {
    #[inline]
    fn default() -> Self {
        Self::HighFidelity
    }
}

impl RenderPath {
    /// Returns `true` when this path enables post-processing (HDR targets,
    /// bloom, tone mapping, FXAA, etc.).
    #[inline]
    #[must_use]
    pub fn supports_post_processing(&self) -> bool {
        matches!(self, Self::HighFidelity)
    }

    /// Returns `true` when this path supports a depth-normal prepass.
    ///
    /// When hardware MSAA is enabled, the prepass Early-Z benefit is lost
    /// for the main scene draw; the prepass may still be scheduled to
    /// supply depth/normals to SSAO and SSSS.
    #[inline]
    #[must_use]
    pub fn requires_z_prepass(&self) -> bool {
        matches!(self, Self::HighFidelity)
    }

    /// Returns the main color attachment format for scene rendering.
    ///
    /// - [`HighFidelity`](Self::HighFidelity): HDR float format (`Rgba16Float`)
    /// - [`BasicForward`](Self::BasicForward): the supplied surface format (LDR)
    #[inline]
    #[must_use]
    pub fn main_color_format(&self, surface_format: wgpu::TextureFormat) -> wgpu::TextureFormat {
        match self {
            Self::HighFidelity => crate::HDR_TEXTURE_FORMAT,
            Self::BasicForward => surface_format,
        }
    }
}

// ---------------------------------------------------------------------------
// ClusteredShadingMode
// ---------------------------------------------------------------------------

/// Controls when clustered forward lighting should be used.
///
/// Myth keeps both forward-lighting paths available:
/// - the classic per-fragment light loop for small light counts
/// - the clustered light-list path for dense dynamic-light scenes
///
/// In [`Auto`](Self::Auto) mode, the renderer switches to clustered shading
/// once the extracted scene light count reaches `threshold`.
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub enum ClusteredShadingMode {
    /// Always use the classic forward light loop.
    ForceOff,
    /// Switch to clustered shading once `threshold` lights are present.
    Auto { threshold: u32 },
    /// Always use clustered shading, even for a single light.
    ForceOn,
}

impl ClusteredShadingMode {
    /// Resolves the effective clustered-lighting state for the current frame.
    #[inline]
    #[must_use]
    pub const fn is_enabled(self, light_count: u32) -> bool {
        match self {
            Self::ForceOff => false,
            Self::ForceOn => true,
            Self::Auto { threshold } => light_count >= threshold,
        }
    }
}

impl Default for ClusteredShadingMode {
    #[inline]
    fn default() -> Self {
        Self::Auto { threshold: 32 }
    }
}

// ---------------------------------------------------------------------------
// GpuDrivenMode
// ---------------------------------------------------------------------------

/// Selects the scene-submission backend policy.
///
/// This setting describes policy only. Adapter capabilities are captured by
/// [`crate::core::GpuDrivenCapabilities`], and backend selection must use that
/// immutable snapshot rather than querying `wgpu` objects during a frame.
///
/// [`Off`](Self::Off) remains the default so applications opt in explicitly.
/// [`Auto`](Self::Auto) and [`Required`](Self::Required) are evaluated before
/// GPU Scene synchronization or RDG topology emission, preserving a clean
/// CPU-direct fallback boundary. `Auto` is performance-adaptive rather than
/// an alias for `Required`: it may keep tiny or highly fragmented cohorts on
/// the CPU, select GPU-driven submission independently for Main/Prepass and
/// the two shadow families, and combine CPU/GPU cohorts in one logical RDG
/// submission. Its cross-frame decision changes only after a successful queue
/// submission and uses hysteresis to avoid backend oscillation.
#[derive(Debug, Default, Clone, Copy, Hash, PartialEq, Eq)]
#[non_exhaustive]
pub enum GpuDrivenMode {
    /// Always use the CPU-direct submission backend.
    #[default]
    Off,
    /// Select the estimated fastest backend per submission family and retained
    /// reuse cohort. Unsupported, tiny, or low-reuse cohorts remain CPU-direct;
    /// profitable cohorts may use GPU-driven submission in the same frame.
    Auto,
    /// Require strict, complete-domain GPU-driven submission. This is also the
    /// deterministic GPU comparison/oracle mode for benchmarking. An
    /// unsupported device, workload, or scene domain fails the frame with a
    /// typed diagnostic instead of silently selecting CPU-direct submission.
    Required,
}

// ---------------------------------------------------------------------------
// GaussianCompositingDomain
// ---------------------------------------------------------------------------

/// Selects the numeric domain used for Gaussian alpha accumulation.
///
/// This is a view-wide policy rather than an asset property: every visible
/// Gaussian is converted into the selected domain before entering the single
/// point-global sort and draw. Asset metadata separately records how its
/// fitted appearance values are encoded.
#[cfg(feature = "3dgs")]
#[derive(Debug, Default, Clone, Copy, Hash, PartialEq, Eq)]
#[non_exhaustive]
pub enum GaussianCompositingDomain {
    /// Blend fitted gamma-2.2 values before resolving the Gaussian layer to
    /// linear premultiplied HDR for composition with the rest of the scene.
    ///
    /// This preserves the encoded-domain alpha blending used by classic 3DGS
    /// training and reference viewers. It describes the Gaussian layer; exact
    /// display-referred blending against an arbitrary HDR background would
    /// require a later background-aware resolve.
    #[default]
    ReferenceEncoded,
    /// Convert each splat to scene-linear light before alpha accumulation.
    ///
    /// This is the physically coherent mode for HDR integration, fog and
    /// relighting, but can differ from the appearance learned by classic 3DGS
    /// assets trained directly against display-encoded images.
    LinearLight,
}

// ---------------------------------------------------------------------------
// GaussianResidencyPolicy
// ---------------------------------------------------------------------------

/// Renderer-wide source-residency policy for Gaussian assets.
///
/// This policy controls the long-lived compact source buffers consumed by the
/// Gaussian preprocess stage. It does not limit file parsing or the transient
/// per-view work buffer, and it is intentionally Gaussian-specific rather
/// than a premature engine-wide neural-rendering abstraction. A residency unit
/// normally corresponds to one CPU page, but the indexed `MythPackedV1` fast
/// path may coalesce several CPU pages into one unit.
#[cfg(feature = "3dgs")]
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
#[non_exhaustive]
pub struct GaussianResidencyPolicy {
    /// Soft high watermark for compact Gaussian source buffers on the GPU.
    ///
    /// Residency units not used by the submitted frame are evicted toward a
    /// lower hysteresis watermark when this value is exceeded. The current
    /// visible working set is never discarded merely to satisfy the soft limit.
    pub gpu_source_budget_bytes: u64,

    /// Maximum compact source bytes normally uploaded by one submitted frame.
    ///
    /// One unit larger than this value may still make forward progress when
    /// no other unit was uploaded by the attempt.
    pub upload_budget_bytes_per_frame: u64,
}

#[cfg(feature = "3dgs")]
impl Default for GaussianResidencyPolicy {
    fn default() -> Self {
        #[cfg(target_arch = "wasm32")]
        {
            Self {
                gpu_source_budget_bytes: 192 * 1024 * 1024,
                upload_budget_bytes_per_frame: 16 * 1024 * 1024,
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            Self {
                gpu_source_budget_bytes: 512 * 1024 * 1024,
                upload_budget_bytes_per_frame: 64 * 1024 * 1024,
            }
        }
    }
}

// ---------------------------------------------------------------------------
// GaussianWorksetPolicy
// ---------------------------------------------------------------------------

/// How a per-view Gaussian workset spends capacity released by coarse
/// source-level visibility rejection.
#[cfg(feature = "3dgs")]
#[derive(Debug, Clone, Copy, Default, Hash, PartialEq, Eq)]
#[non_exhaustive]
pub enum GaussianBudgetStrategy {
    /// Sample the post-LOD, pre-visibility reference domain and leave the
    /// shares of rejected Regions unused.
    PreserveReferenceDensity,
    /// Redistribute the complete workset capacity over surviving candidates.
    ///
    /// This is the historical renderer behaviour and remains the default for
    /// visual compatibility.
    #[default]
    FillVisible,
}

/// Per-view transient Gaussian workset policy.
///
/// The configured limit is always intersected with the device's storage
/// buffer limits after accounting for projected splats, exact radix key
/// buffers, and the sorter's internal histogram buffer.
#[cfg(feature = "3dgs")]
#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
#[non_exhaustive]
pub struct GaussianWorksetPolicy {
    /// Preferred maximum number of pre-cull splats in the view-domain workset.
    ///
    /// Values must be non-zero. Invalid runtime updates retain the last valid
    /// policy instead of making Gaussian rendering disappear.
    pub max_active_splats: u32,

    /// Capacity redistribution semantics after source-level visibility tests.
    pub budget_strategy: GaussianBudgetStrategy,

    /// Frame interval for asynchronous post-cull visibility samples.
    ///
    /// Zero disables the diagnostic path. The field only exists with
    /// `rdg_bench_support`; shipping builds allocate no readback buffers and
    /// encode no telemetry copies.
    #[cfg(feature = "rdg_bench_support")]
    pub visible_stats_sample_interval: u64,
}

#[cfg(feature = "3dgs")]
impl Default for GaussianWorksetPolicy {
    fn default() -> Self {
        #[cfg(target_arch = "wasm32")]
        {
            Self {
                max_active_splats: 2_000_000,
                budget_strategy: GaussianBudgetStrategy::default(),
                #[cfg(feature = "rdg_bench_support")]
                visible_stats_sample_interval: 0,
            }
        }
        #[cfg(not(target_arch = "wasm32"))]
        {
            Self {
                max_active_splats: 4_000_000,
                budget_strategy: GaussianBudgetStrategy::default(),
                #[cfg(feature = "rdg_bench_support")]
                visible_stats_sample_interval: 0,
            }
        }
    }
}

// ---------------------------------------------------------------------------
// GaussianLodPolicy
// ---------------------------------------------------------------------------

/// Transport-neutral runtime LOD policy for out-of-core Gaussian scenes.
///
/// MGS consumes authored geometric error when it is available and selects the
/// coarsest representation that still satisfies [`Self::target_error_pixels`].
/// Sources without authored error, including Streamed SOG compatibility
/// assets, use the fallback distance bands. A zero scene budget leaves quality
/// uncapped by the application, while the renderer still constrains streamed
/// selection to the real per-view workset capacity of the device.
#[cfg(feature = "3dgs")]
#[derive(Debug, Clone, Copy)]
#[non_exhaustive]
pub struct GaussianLodPolicy {
    /// Maximum projected authored geometric error, in pixels.
    pub target_error_pixels: f32,
    /// Positive source-space distance of the fallback LOD0-to-LOD1 transition.
    pub fallback_lod_base_distance: f32,
    /// Geometric ratio between fallback transitions; must be finite and at least 1.2.
    pub fallback_lod_multiplier: f32,
    /// Multiplier applied directly behind the camera; must be finite and at least one.
    pub behind_penalty: f32,
    /// Application cap for visible splats, including static Gaussian splats.
    ///
    /// Zero selects the renderer's device-derived workset budget. A non-zero
    /// value is an additional upper bound; it can never raise the safe device
    /// capacity.
    pub scene_splat_budget: u64,
}

#[cfg(feature = "3dgs")]
impl PartialEq for GaussianLodPolicy {
    fn eq(&self, other: &Self) -> bool {
        self.target_error_pixels.to_bits() == other.target_error_pixels.to_bits()
            && self.fallback_lod_base_distance.to_bits()
                == other.fallback_lod_base_distance.to_bits()
            && self.fallback_lod_multiplier.to_bits() == other.fallback_lod_multiplier.to_bits()
            && self.behind_penalty.to_bits() == other.behind_penalty.to_bits()
            && self.scene_splat_budget == other.scene_splat_budget
    }
}

#[cfg(feature = "3dgs")]
impl Eq for GaussianLodPolicy {}

#[cfg(feature = "3dgs")]
impl Default for GaussianLodPolicy {
    fn default() -> Self {
        Self {
            target_error_pixels: 1.5,
            fallback_lod_base_distance: 5.0,
            fallback_lod_multiplier: 3.0,
            behind_penalty: 1.0,
            scene_splat_budget: 0,
        }
    }
}

/// Snapshot of the last submitted Gaussian source-residency transaction.
///
/// These counters describe compact, persistent source buffers. They do not
/// include the transient projected-splat/sort workset, allocator slack, or
/// other renderer resources. Abandoned render-graph attempts never update the
/// snapshot.
#[cfg(feature = "3dgs")]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GaussianResidencyStats {
    pub(crate) submitted_frame: u64,
    pub(crate) resident_units: u64,
    pub(crate) resident_source_bytes: u64,
    pub(crate) requested_units: u64,
    pub(crate) requested_upload_bytes: u64,
    pub(crate) cache_miss_units: u64,
    pub(crate) cache_miss_bytes: u64,
    pub(crate) uploaded_units: u64,
    pub(crate) uploaded_bytes: u64,
    pub(crate) deferred_units: u64,
    pub(crate) deferred_bytes: u64,
    pub(crate) evicted_units: u64,
    pub(crate) evicted_bytes: u64,
    pub(crate) over_budget: bool,
}

#[cfg(feature = "3dgs")]
impl GaussianResidencyStats {
    /// Renderer frame index of the last submitted residency transaction.
    #[must_use]
    pub const fn submitted_frame(self) -> u64 {
        self.submitted_frame
    }

    /// Number of independently resident source units after the transaction.
    ///
    /// A unit is normally one CPU page. A fully active indexed `MythPackedV1`
    /// asset may merge several CPU pages into one physical residency unit.
    #[must_use]
    pub const fn resident_units(self) -> u64 {
        self.resident_units
    }

    /// Deduplicated bytes retained by compact Gaussian source buffers.
    #[must_use]
    pub const fn resident_source_bytes(self) -> u64 {
        self.resident_source_bytes
    }

    /// Number of unique source-residency units requested by the submitted graph.
    #[must_use]
    pub const fn requested_units(self) -> u64 {
        self.requested_units
    }

    /// Estimated upload bytes for all requested units had they been absent.
    #[must_use]
    pub const fn requested_upload_bytes(self) -> u64 {
        self.requested_upload_bytes
    }

    /// Number of requested units absent at the start of live preparation.
    #[must_use]
    pub const fn cache_miss_units(self) -> u64 {
        self.cache_miss_units
    }

    /// Estimated upload bytes represented by cache misses.
    #[must_use]
    pub const fn cache_miss_bytes(self) -> u64 {
        self.cache_miss_bytes
    }

    /// Number of cache-miss units published by the submitted transaction.
    #[must_use]
    pub const fn uploaded_units(self) -> u64 {
        self.uploaded_units
    }

    /// Estimated source bytes uploaded by the submitted transaction.
    #[must_use]
    pub const fn uploaded_bytes(self) -> u64 {
        self.uploaded_bytes
    }

    /// Number of cache-miss units deferred by the upload budget.
    #[must_use]
    pub const fn deferred_units(self) -> u64 {
        self.deferred_units
    }

    /// Estimated source bytes deferred by the upload budget.
    #[must_use]
    pub const fn deferred_bytes(self) -> u64 {
        self.deferred_bytes
    }

    /// Number of units retired by replacement, TTL, or budget eviction.
    #[must_use]
    pub const fn evicted_units(self) -> u64 {
        self.evicted_units
    }

    /// Deduplicated physical source bytes released by eviction.
    #[must_use]
    pub const fn evicted_bytes(self) -> u64 {
        self.evicted_bytes
    }

    /// Whether the protected submitted working set still exceeds its soft budget.
    #[must_use]
    pub const fn over_budget(self) -> bool {
        self.over_budget
    }
}

// ---------------------------------------------------------------------------
// GaussianWorksetStats
// ---------------------------------------------------------------------------

/// Snapshot of the Gaussian worksets built for the last submitted view.
///
/// Counts are CPU-known, pre-cull values and are published only after the GPU
/// queue accepts the frame. Graph attempts that are abandoned or fail before
/// submission never replace this snapshot. `visible_splats` is deliberately
/// optional: Myth does not stall the GPU every frame merely to read the
/// preprocess counter back to the CPU.
#[cfg(feature = "3dgs")]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GaussianWorksetStats {
    pub(crate) submitted_frame: u64,
    pub(crate) scene_id: u32,
    pub(crate) camera_id: u128,
    pub(crate) workset_count: u32,
    pub(crate) reference_splats: u64,
    pub(crate) candidate_splats: u64,
    pub(crate) preserve_selected_splats: u64,
    pub(crate) refilled_splats: u64,
    pub(crate) selected_splats: u64,
    pub(crate) visible_splats: Option<u64>,
    pub(crate) capacity_splats: u64,
    pub(crate) radix_sort_padding_splats: u64,
    pub(crate) dropped_splats: u64,
}

#[cfg(feature = "3dgs")]
impl GaussianWorksetStats {
    /// Renderer frame index of the submitted view.
    #[must_use]
    pub const fn submitted_frame(self) -> u64 {
        self.submitted_frame
    }

    /// Scene identity of the submitted view.
    #[must_use]
    pub const fn scene_id(self) -> u32 {
        self.scene_id
    }

    /// Camera identity of the submitted view.
    #[must_use]
    pub const fn camera_id(self) -> u128 {
        self.camera_id
    }

    /// Number of view-domain Gaussian worksets in the view (zero or one).
    #[must_use]
    pub const fn workset_count(self) -> u32 {
        self.workset_count
    }

    /// Post-LOD splats in the reference domain before source-level Region
    /// visibility rejection.
    #[must_use]
    pub const fn reference_splats(self) -> u64 {
        self.reference_splats
    }

    /// Source splats offered to the per-view worksets before capacity sampling.
    #[must_use]
    pub const fn candidate_splats(self) -> u64 {
        self.candidate_splats
    }

    /// Candidates retained when sampling the reference domain without
    /// redistributing shares assigned to rejected Regions.
    #[must_use]
    pub const fn preserve_selected_splats(self) -> u64 {
        self.preserve_selected_splats
    }

    /// Additional candidates admitted by redistributing unused reference-domain
    /// capacity over visible candidates.
    #[must_use]
    pub const fn refilled_splats(self) -> u64 {
        self.refilled_splats
    }

    /// Splats admitted to preprocess before frustum and projection culling.
    #[must_use]
    pub const fn selected_splats(self) -> u64 {
        self.selected_splats
    }

    /// Splats surviving GPU preprocess culling, when an asynchronous sample is available.
    ///
    /// The normal real-time path currently returns `None`; obtaining this
    /// counter must never introduce a synchronous GPU readback.
    #[must_use]
    pub const fn visible_splats(self) -> Option<u64> {
        self.visible_splats
    }

    /// Aggregate safe device capacity of the worksets present in this view.
    #[must_use]
    pub const fn capacity_splats(self) -> u64 {
        self.capacity_splats
    }

    /// Inactive radix-sort key slots allocated after the selected range.
    ///
    /// The portable sorter uses exact key buffers, so this is currently zero.
    #[must_use]
    pub const fn radix_sort_padding_splats(self) -> u64 {
        self.radix_sort_padding_splats
    }

    /// Candidates not selected by the active workset policy.
    ///
    /// Under [`GaussianBudgetStrategy::PreserveReferenceDensity`] this includes
    /// capacity intentionally left with source-level visibility holes rather
    /// than only candidates rejected by a hard capacity ceiling.
    #[must_use]
    pub const fn dropped_splats(self) -> u64 {
        self.dropped_splats
    }

    /// Fraction of safe workset capacity selected by this view.
    #[must_use]
    pub fn utilization(self) -> f32 {
        if self.capacity_splats == 0 {
            0.0
        } else {
            self.selected_splats as f32 / self.capacity_splats as f32
        }
    }
}

/// Health and latest result of the opt-in asynchronous Gaussian visible-count recorder.
///
/// This diagnostic surface exists only in benchmark-support builds. A healthy
/// validation run has zero map errors. `dropped_samples` counts requested
/// samples that could not complete the bounded copy/readback path; it lets a
/// probe distinguish recorder pressure or a culled graph path from a missing
/// Gaussian workload.
#[cfg(all(feature = "3dgs", feature = "rdg_bench_support"))]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct GaussianVisibleWorksetDiagnostics {
    pub(crate) latest: Option<GaussianWorksetStats>,
    pub(crate) dropped_samples: u64,
    pub(crate) map_errors: u64,
}

#[cfg(all(feature = "3dgs", feature = "rdg_bench_support"))]
impl GaussianVisibleWorksetDiagnostics {
    /// Latest completed sample, which may lag the current renderer frame.
    #[must_use]
    pub const fn latest(self) -> Option<GaussianWorksetStats> {
        self.latest
    }

    /// Requested samples skipped by a full ring or an unencoded graph path.
    #[must_use]
    pub const fn dropped_samples(self) -> u64 {
        self.dropped_samples
    }

    /// GPU buffer mapping failures observed by the recorder.
    #[must_use]
    pub const fn map_errors(self) -> u64 {
        self.map_errors
    }
}

// ---------------------------------------------------------------------------
// RendererSettings
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// RendererInitConfig (static, init-only)
// ---------------------------------------------------------------------------

/// Static initialization parameters for the GPU context.
///
/// Consumed once during [`Renderer::init`] to create the wgpu instance,
/// adapter, device, and core resources. These values **cannot** be changed
/// at runtime without destroying and rebuilding the entire GPU context.
///
/// # Example
///
/// ```rust,ignore
/// use myth::render::RendererInitConfig;
///
/// let config = RendererInitConfig {
///     power_preference: wgpu::PowerPreference::LowPower,
///     ..Default::default()
/// };
/// ```
#[derive(Debug, Clone)]
pub struct RendererInitConfig {
    /// Force a specific wgpu backend (Vulkan, Metal, DX12, …).
    ///
    /// `None` lets wgpu choose the best available backend for the platform.
    /// Override this only when debugging backend-specific issues.
    pub backends: Option<wgpu::Backends>,

    /// GPU adapter selection preference.
    ///
    /// - `HighPerformance`: Prefer discrete / dedicated GPU (default)
    /// - `LowPower`: Prefer integrated GPU (better battery life)
    pub power_preference: wgpu::PowerPreference,

    /// Required wgpu features that must be supported by the adapter.
    ///
    /// The engine will fail to initialize if these features are unavailable.
    /// Use with caution on WebGPU targets where feature support varies.
    pub required_features: wgpu::Features,

    // /// Required wgpu limits (max buffer sizes, binding counts, etc.).
    // pub required_limits: wgpu::Limits,
    /// Depth buffer texture format.
    ///
    /// Defaults to `Depth32Float` — pure 32-bit floating-point depth with
    /// maximum precision and full `COPY_SRC`/`COPY_DST` support on all
    /// backends (including WebGPU).
    pub depth_format: wgpu::TextureFormat,
}

impl Default for RendererInitConfig {
    fn default() -> Self {
        Self {
            backends: None,
            power_preference: wgpu::PowerPreference::None,
            required_features: wgpu::Features::empty(),
            // required_limits: wgpu::Limits::default(),
            depth_format: wgpu::TextureFormat::Depth32Float,
        }
    }
}

// ---------------------------------------------------------------------------
// RendererSettings (dynamic, runtime-mutable)
// ---------------------------------------------------------------------------

/// Runtime rendering configuration.
///
/// Controls pipeline topology, presentation mode, and quality knobs that
/// can be changed at any time via [`Renderer::update_settings`]. The
/// renderer performs an internal diff and applies only the changes that
/// actually differ from the current state.
///
/// # Example
///
/// ```rust,ignore
/// use myth::render::{RendererSettings, RenderPath};
///
/// // High-performance gaming setup
/// let game = RendererSettings {
///     path: RenderPath::HighFidelity,
///     vsync: false,
///     ..Default::default()
/// };
///
/// // Battery-friendly mobile setup
/// let mobile = RendererSettings {
///     path: RenderPath::BasicForward,
///     vsync: true,
///     ..Default::default()
/// };
/// ```
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RendererSettings {
    /// The rendering pipeline topology.
    ///
    /// Determines which passes are assembled into the frame graph and which
    /// post-processing effects are available. See [`RenderPath`].
    pub path: RenderPath,

    /// Enable vertical synchronization (VSync).
    ///
    /// When `true`, the frame rate is capped to the display refresh rate,
    /// reducing screen tearing and power consumption.
    /// When `false`, the frame rate is uncapped, which may cause tearing
    /// but reduces input latency.
    pub vsync: bool,

    /// Global anisotropic filtering level for default texture samplers.
    ///
    /// Higher values produce sharper textures at oblique angles at a
    /// modest GPU cost. Common values: 1 (disabled), 4, 8, 16.
    pub anisotropy_clamp: u16,

    /// Runtime policy for clustered forward lighting.
    ///
    /// This controls whether Myth injects the clustered-lighting compute
    /// passes for the current frame or falls back to the classic forward
    /// light loop for small-light-count scenes.
    pub clustered_shading: ClusteredShadingMode,

    /// Runtime policy for GPU-driven scene submission.
    ///
    /// The default remains [`GpuDrivenMode::Off`], preserving CPU-direct
    /// behavior until an application explicitly opts into the GPU backend.
    pub gpu_driven: GpuDrivenMode,

    /// Compact Gaussian source-page upload and residency policy.
    #[cfg(feature = "3dgs")]
    pub gaussian_residency: GaussianResidencyPolicy,

    /// View-wide numeric domain used for Gaussian alpha accumulation.
    #[cfg(feature = "3dgs")]
    pub gaussian_compositing_domain: GaussianCompositingDomain,

    /// Transient per-view Gaussian projection and sort workset policy.
    #[cfg(feature = "3dgs")]
    pub gaussian_workset: GaussianWorksetPolicy,

    /// Out-of-core Gaussian screen-error, fallback-distance and scene-budget policy.
    #[cfg(feature = "3dgs")]
    pub gaussian_lod: GaussianLodPolicy,
}

impl Default for RendererSettings {
    fn default() -> Self {
        Self {
            path: RenderPath::default(),
            vsync: true,
            anisotropy_clamp: 1,
            clustered_shading: ClusteredShadingMode::default(),
            gpu_driven: GpuDrivenMode::default(),
            #[cfg(feature = "3dgs")]
            gaussian_residency: GaussianResidencyPolicy::default(),
            #[cfg(feature = "3dgs")]
            gaussian_compositing_domain: GaussianCompositingDomain::default(),
            #[cfg(feature = "3dgs")]
            gaussian_workset: GaussianWorksetPolicy::default(),
            #[cfg(feature = "3dgs")]
            gaussian_lod: GaussianLodPolicy::default(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{ClusteredShadingMode, RendererSettings};

    #[test]
    fn clustered_auto_threshold_switches_at_threshold() {
        let mode = ClusteredShadingMode::Auto { threshold: 16 };
        assert!(!mode.is_enabled(15));
        assert!(mode.is_enabled(16));
        assert!(mode.is_enabled(64));
    }

    #[test]
    fn clustered_force_modes_override_threshold_logic() {
        assert!(!ClusteredShadingMode::ForceOff.is_enabled(10_000));
        assert!(ClusteredShadingMode::ForceOn.is_enabled(0));
    }

    #[test]
    fn renderer_settings_default_clustered_mode_is_auto() {
        assert_eq!(
            RendererSettings::default().clustered_shading,
            ClusteredShadingMode::Auto { threshold: 32 }
        );
    }
}
