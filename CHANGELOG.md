# Changelog

## Unreleased

This section covers changes since v0.3.0. The 3D Gaussian Splatting APIs remain
experimental. MGS `0.13` is the wire schema for the MGS 1.0 Freeze Candidate.
Gaussian Package `0.17` and Myth Collision Stream (MCS) `0.1` are also pre-release
formats.

See the [0.3 → 0.4 upgrade guide](docs/guide/upgrade-0.4.md) for a migration
checklist for Rust, Python, and authored assets.

### Major Changes

- Added a temporary Safari/WebKit WebGPU upload compatibility path. Affected
  WebKit runtimes defer transactional RDG uploads as ordered CPU payloads and
  flush them with Queue writes immediately before submission, avoiding the
  WebKit 315186 unified-command-encoder regression while native and other web
  engines retain the staging-belt path. Web builds now log uncaptured GPU errors
  and device loss; removal criteria are recorded in the architecture guide.

- Reworked the RenderGraph frontend around demand-driven preparation and a
  renderer-owned persistent Render World.
  - Feature pipelines, asset textures, draw plans, scene buffers, and global
    state are materialized only after Dead Pass Elimination proves that they
    are needed.
  - Frame attempts now publish persistent state transactionally, with explicit
    abandonment/rollback behavior, retained-capacity controls, benchmark-only
    GPU timings, and attempt-scoped diagnostics.
  - A Scene mutation journal lets unchanged frames reuse previously derived
    render authority. It tracks topology, transform, mesh/skin/morph, and
    Gaussian-instance changes incrementally; materials use asset epochs and
    snapshots, while cameras and lights remain per-frame extracted. Transform
    settlement is now linear in the affected scene work.

- Added a three-stage frame pipeline that publishes a SceneFrame and a
  renderer-owned RenderWorldFrame before submitting a view. Multiple views
  can share published scene inputs and retain their own camera, output,
  sorting and temporal history. Synchronous frame scheduling remains the
  default. Native frame pipelining, parallel scene work, optional background
  pipeline creation and the driver pipeline cache have explicit controls.

- Added versioned Scene IO and project support, plus a native Editor preview.
  The Editor supports source asset import and reimport, recovery, scene
  editing, materials, behaviours, animation sequences, cameras and preview
  outputs. Scene IO writes version 12. A reader, validation step and examples
  are available independently of the Editor through the `scene-io` feature.

- Added native Terrain preview behind the `terrain` feature. It includes an
  offline cooker, validated paged runtime assets, streaming and LOD, collision
  and origin shifting, PBR layers, and terrain-authored vegetation, roads and
  water. The Editor can validate and cook candidate edits before applying them.

- Added experimental, opt-in GPU-driven mesh submission through
  `GpuDrivenMode::{Off, Auto, Required}`. `Off` remains the default; `Auto`
  selects direct CPU submission or persistent GPU Scene culling and indirect
  submission for each main/prepass and shadow family. `Required` returns a
  typed diagnostic instead of falling back when any requested family is
  unsupported.

- Rebuilt the experimental Gaussian renderer around compact, paged
  `GaussianAsset` data.
  - Resident PLY, NPZ, SPZ, and PlayCanvas/SuperSplat SOG v2 assets now enter
    encoding-aware runtime pages instead of an expanded render-time cloud.
    Persistent GPU source residency, upload budgets, per-view global worksets,
    a single global splat sort per view, and read-only residency/workset
    snapshots are shared across resident and streamed sources.
  - Added true out-of-core Streamed SOG compatibility and the pre-release MGS
    runtime (schema `0.13`). MGS supports Loose resources and Packed `.mgs`
    transport over HTTP Range, with integrity-verified indexes and resource
    byte ranges plus bounded request and decode caches.
  - LOD state is tracked independently per view and per instance.
    `GaussianLodConstraint::{Progressive, Adaptive, CoarsestOnly}` uses authored
    screen-space error, hysteresis, scene/device budgets, visibility grace, and
    complete CPU/GPU readiness to switch representations atomically without
    partial-level holes.
  - Added `GaussianRuntimePreset::{Performance, Balanced, Quality}` together
    with transport, cache, residency, workset, LOD, and presentation telemetry.
    `GaussianBudgetStrategy::{PreserveReferenceDensity, FillVisible}` chooses
    between preserving stable authored sampling density and filling available
    visible capacity, with region-level source culling and telemetry for each
    stage of workset construction. Static PLY/NPZ/SPZ/SOG sources remain fully
    CPU-resident; out-of-core behavior is specific to Streamed SOG and MGS.

- Added experimental, opt-in native Gaussian lighting and shadowing.
  - The portable WGSL path reuses Myth's directional, point, and spot lights,
    ambient lighting, clustered-light records, PMREM environment lighting,
    atmosphere transmittance, and existing 2D/cube shadow atlases.
  - Meshes can cast shadows onto native-lit Gaussian surfaces, and Gaussian
    instances can cast into directional cascades, spot maps, and point-light
    cube faces for mesh receivers. Static, MGS, and Streamed SOG sources share
    the same transactional residency mechanism for main-view and shadow demand.
  - The established radiance-only path remains the default and allocates no
    native-lighting attachments. Native surface extraction and Gaussian shadow
    casting must each be enabled per instance; the separate renderer
    shadow-projection cache is also disabled by default and requires explicit
    opt-in.
  - This first native surface model approximates normals and material response from
    fitted radiance. Gaussian shadows use opaque alpha-cut depth; colored,
    transmissive, and continuous-density shadows are not yet supported.

- Added pre-release Gaussian Package schema `0.17` for portable scene guides.
  Packages can bind a visual asset and collision companion while defining
  ordered Views and Tours, Package-space structured Markers, and WebP
  thumbnails/media. Parsing and loading enforce strict URI, digest,
  cross-reference, and media quotas, while runtime media bindings stay lazy.
  A Package with an MGS visual can authenticate a Packed MCS `0.1` companion
  and stream collision coverage independently of the visual. Camera-view
  handoffs use schema `0.2` and Package build identity uses `v0.7`.
  `GaussianPackageAsset` clones own anonymous visual and collision resources
  until the last clone is released. Cached streamed visuals remain owned by
  `AssetServer`. Failed or cancelled loads roll back transactionally.

### Breaking Changes / Upgrade Notes

- Corrected `CustomPassHook<'frame>` to the one-shot `FnOnce` contract already
  used by `FrameComposer::add_custom_pass`, and tied its graph argument to the
  frame lifetime. Code that directly stored this public alias must now consume
  it when invoking the hook; `add_custom_pass` call sites are unchanged.
- Normalized the Scene API around mutation-aware read and edit boundaries.
  Read accessors such as `get_node`, `get_name`, `get_mesh`, `get_camera`, and
  `get_light` are now `node`, `name`, `mesh`, `camera`, and `light`;
  `get_global_transform` and `get_bbox_of_node` are now `world_transform` and
  `subtree_world_bounds`. `world_transform` now returns `Option` instead of
  fabricating an identity for a missing node; use `*_mut` only as a
  conservative escape hatch.
- Replaced the old `SceneNode` fluent wrapper with `NodeEditor`, returned by
  `Scene::edit_node(handle)`. The former mutable bundle queries now have exact
  read/edit paths: use `main_camera_bundle` / `camera_bundle` with
  `edit_main_camera_bundle` / `edit_camera_bundle`, `light_bundle` with
  `edit_light_bundle`, and `mesh` plus `edit_node_transform` for the old
  `query_mesh_bundle` use case.
- Replaced the render-time `GaussianCloudHandle` model with
  `GaussianAssetHandle` and `GaussianInstance`. AssetServer Gaussian loaders
  now return `GaussianAssetHandle`; use `add_gaussian_asset`,
  `set_gaussian_asset`, `gaussian_asset`, and `has_gaussian_assets` in place of
  the former `*_gaussian_cloud` methods. `GaussianCloud` remains only as a CPU
  reference/export DTO; adapt legacy covariance data explicitly with
  `GaussianCloud::try_pack_myth_packed_v1()` or use
  `GaussianPackedV1Builder` for new producers. Rust Gaussian producers must
  also replace `GaussianCloud::color_space` with `appearance_encoding` and use
  `GaussianAppearanceEncoding` instead of the texture-oriented `ColorSpace`.
- Updated the Python 3DGS surface in the same way: `GaussianCloud`,
  `add_gaussian_cloud`, and `color_space` are now `GaussianAsset`,
  `add_gaussian_asset`, and `appearance_encoding`; the former `"srgb"` value is
  now `"gamma22"`, while `"linear"` is unchanged. Python also gains resident
  SPZ v4 and bundled SOG v2 loaders, but does not yet expose the complete async
  MGS or Gaussian Package loading surface.
- Renamed the former `gaussian-npz` and `gaussian-spz` features to
  `3dgs-npz` and `3dgs-spz`; see Feature Flags below for the complete namespace.
- Untagged SPZ v4 assets now default to the official RUB convention. Content
  known to come from a SplatTransform raw-RDF workflow must explicitly select
  `SpzUntaggedSourceFrame::SplatTransformRawRdf`; valid file metadata always
  takes precedence and malformed or contradictory declarations fail loading.
- `UiPass::begin_frame` now returns `UiFrameInput`. Run UI code through
  `UiFrameInput::run`, then pass its `UiFrameOutput` to
  `UiPass::end_frame(window, output)` so egui's complete plugin lifecycle runs.
- Custom `RenderableMaterialTrait` implementations must store a stable,
  per-instance `MaterialPublicationGate`, return it from `publication_gate()`,
  and hold its write side for rendering-relevant mutations. Fields generated
  by `#[myth_material]` are now private; replace direct access with
  `uniforms()` / `uniforms_mut()`, `settings()` / `settings_mut()`, generated
  texture accessors, and `auto_sync_texture_to_uniforms()` /
  `set_auto_sync_texture_to_uniforms()`.
- The public winit `process_window_event` adapter now takes a third
  `coordinate_scale: Vec2` argument and no longer handles resize lifecycle
  events. Custom integrations should handle resize separately and forward
  locked-cursor relative motion through the new `process_device_event`.
- Low-level custom RenderGraph nodes must use `PrepareContext::queue_writes`
  instead of its former raw `queue`; execute-time graph contexts no longer
  expose a queue that can submit or present outside the Composer transaction.
  The raw `ResourceManager::prepare_mesh` compatibility entry point was also
  removed in favor of graph-planned, deferred scene preparation.
- `TransparentFeature::add_to_graph` now returns `TransparentOutputs` instead
  of only a colour `TextureNodeId`. Custom graph integrations should propagate
  both `.color` and `.active_depth`; this prevents later passes from combining
  the transparent colour result with a stale depth SSA version.
- Removed the publicly callable `RenderGraph::commit_submitted_histories` and
  `commit_submitted_persistent_resources` escape hatches. Submission authority
  is now exact to one graph attempt and is consumed by the renderer's unified
  post-submit publication step, so history/cache state cannot be published by
  safe code before the matching command buffer reaches the queue.
- Removed the unused BRDF LUT runtime path, including `BrdfLutFeature`, the
  ResourceManager BRDF APIs, the `entry/utility/brdf_lut` shader, and generated
  `t_brdf_lut` / `s_brdf_lut` bindings. Built-in physical materials continue
  to use the analytic `DFGApprox` path.
- The MGS reader requires schema `0.13` for Loose and Packed assets. Recook
  earlier MGS assets from the original source with a matching Myth Gaussian
  Toolchain. New Packages use `0.17`, and the reader also accepts `0.15` within
  its original PlayCanvas companion contract. Packed MCS and its
  `packedIndexDigest` require Package `0.17`. Rebuild other Package generations
  and regenerate their digests from the source inputs.
- `AssetStorage::global_version()` now returns `u64` instead of `u32`; update
  explicit type annotations that store this mutation epoch.
- Manual consumers of `ExtractedScene` use `RenderRows` and
  `previous_world_matrix(index)`. Keep a stable `ViewId` per output that
  owns temporal history. `Prefab::animations` uses shared
  `Arc<AnimationClip>` values.
- `MaterialSettings` adds `blend_state`. Update exhaustive struct literals
  or start from `Default::default()` before overriding relevant fields.
- Python `render_and_record` uses only the output submitted by the current
  call. A missing recordable frame or an output-size mismatch produces
  `RuntimeError` instead of reusing a previous frame.

### Feature Flags

- `3dgs` enables the core paged Gaussian runtime, PLY, MGS, and Package paths.
- `3dgs-npz` and `3dgs-spz` add the corresponding resident source formats;
  `3dgs-sog` adds bundled and Streamed SOG; `3dgs-voxel` adds PlayCanvas and
  SplatTransform voxel collision; `3dgs-full` enables the complete set.
- `deadlock_detection` now opts the workspace crates into the development
  deadlock detector; it is no longer enabled implicitly.
- `rdg_bench_support` enables benchmark-only RenderGraph/Gaussian diagnostics
  and validation readbacks without adding them to shipping builds.
- `scene-io` and `terrain` opt into their respective SDK components.
- `parallel_animation` and `parallel_transforms` expose optional native
  parallel scene stages. `driver_pipeline_cache` exposes the driver cache
  path. Use the runtime controls to enable them.

### Refactored / Changed

- Separated source appearance encoding from view compositing.
  `GaussianAppearanceEncoding::{Gamma22, Linear}` describes fitted asset
  values, while `GaussianCompositingDomain::{ReferenceEncoded, LinearLight}`
  controls the view. Mixed sources still retain a single global workset, sort,
  and draw so cross-instance transparency ordering is preserved.
- Made Gaussian source coordinate bases explicit asset metadata and moved
  format conversion out of hard-coded shader transforms. SPZ v4 degree-4
  assets now preserve and render all 25 SH coefficients; lower-degree assets
  retain their compact fast path.
- Hardened asset transport with bounded and cancellable reads, strict HTTP
  Range/full-response contracts, signed-query handling, secret-redacted
  diagnostics, and explicit web URL/security validation.
- Optimized MGS page and table rANS decoding, incremental streaming
  planning, warm residency updates, global bind-group cache collection, and
  Gaussian shadow projection. Shadow views no longer perform a redundant radix
  sort, and projection dispatches are batched where supported.

### Added

- Added LTC rectangular area lights and optional area-light shadows, and
  introduced PCSS soft shadows for supported light types. Added Bistro as a
  desktop lighting and temporal-quality scene with external assets.
- Added animation frame-crossing events, action phase and finite-loop
  controls, exact affine node transforms, shared material buffers, explicit
  blend state, and custom depth, shadow and transparency controls.
- Added `Camera::screen_ray` and `Scene::raycast` for scene-authoritative CPU
  picking of CPU-readable static triangle meshes, including exact or
  bounds-only results and explicit limitation flags. Gaussian content has a
  separate bounded, asynchronous submitted-frame visual picker through
  `Renderer::request_visual_pick` / `try_resolve_visual_pick`.
- Added compressed voxel collision companions, capsule/sphere queries,
  `WalkControls`, straight-line Point-and-Go steering (not pathfinding), Free
  Flight, and collision/no-clip transitions. The expanded Gaussian Viewer
  combines robust outlier-resistant framing, Orbit/First Person navigation,
  visual selection, and optional voxel walking.
- Added scene-authoritative Gaussian LOD, grid, and radial reveal
  presentations. Radial reveals expose independent visual/shape bands,
  bounded dot budgets, and submitted-view coverage telemetry for coordinating
  staged presentation effects.
- Added platform-independent `Active` / `Occluded` / `Suspended` application
  lifecycle events, continuity generations, surface suspend/resume/recovery,
  input release, stale-pick invalidation, and memory-pressure cache trimming.
- Added an on-demand one-shot final-LDR frame readback for both windowed and
  headless rendering. Requests can be cancelled and polled without blocking;
  no capture texture or readback buffer exists while the feature is idle.
- Added continuous camera update APIs for animated perspective FOV,
  orthographic size, and pose changes that should preserve temporal history;
  explicit camera cuts still take precedence.
- Added native `GltfLoader::load_from_bytes_sync` for caller-authenticated
  in-memory GLB/glTF payloads without reopening a filesystem path.

### Fixed

- Bounded animation event dispatch per mixer update when playback crosses
  large numbers of markers or loops.
- Preserved exact local affine overrides and per-action playback policy, loop
  limit and event layer across Scene IO saves and reloads.

- Fixed a Streamed SOG regression affecting large regions that multiplied
  physical page dispatches by logical region ownership. Physical pages are
  merged once while region data remains presentation evidence, restoring the
  dense and lazy warm-source streaming paths without changing selected splats.
- Fixed recovery from transient MGS/Streamed SOG transport and worker failures
  by adding bounded retries, while integrity, range, codec, and cancellation
  failures remain terminal. Active representations are retained through
  recovery, and progressive LOD visibility and atomic-transition reporting no
  longer produce partial or stale presentation state.
- Packed Gaussian HTTP range reads now use the bounded retry policy for
  transient server responses such as HTTP 503. Invalid partial responses
  and unsatisfiable ranges remain terminal.
- Fixed consumed, interrupted, focus-lost, cursor-leave, and late physical
  pointer-release boundaries across scene input and egui, preventing stuck
  buttons, drags, selections, and duplicate release events.
- Fixed egui multipass/plugin lifecycle handling, including hidden overlay
  frames, selectable-label cleanup, and drag-and-drop cleanup.
- Fixed Web canvas resize events that arrived while asynchronous WebGPU startup
  was still pending, and strengthened document/canvas visibility wake-up and
  surface recovery behavior.
- Fixed SOG palette-label padding canonicalization and hardened Codebook-Q16
  runtime bounds and malformed-data rejection.
- Fixed transient RenderGraph identity aliasing, retained SSSS preparation
  state, inactive environment-resource retirement, and repeated allocation of
  topology-diagnostic storage.
- Fixed indirect prepared-bind-group access validation so cross-pass consumers
  must declare the exact logical SSA dependencies of the construction they
  received, even when several constructions reuse one physical WGPU bind
  group. Graph-derived custom views now preserve their logical origin, while
  source-erased raw and tracked buffer/texture-view bindings remain
  owner-scoped in debug builds.
- Fixed RenderGraph bind-group cache identity so each entry's binding slot and
  resource arity participate in equality and hashing; descriptors that append
  the same resource IDs under different slots can no longer reuse the wrong
  physical WGPU bind group. Manual key producers now use the slot-aware
  `push_resource_entry` and `push_buffer_entry` APIs instead of `with_resource`.
- Prevented independently-lived `COPY_DST` RenderGraph textures from sharing a
  physical allocation within one frame, so graph-wide prepare uploads cannot
  overwrite another independent root. These transients remain reusable across
  frames, while textures without `COPY_DST` retain same-frame lifetime
  aliasing. Explicit in-place SSA versions remain one intentional alias group.
- Fixed missed transient reuse when logical resources are registered in a
  different order from their compiled first use. Inverted graphs now place
  live roots chronologically with retained linear scratch, while already
  ordered graphs keep the direct fast path and `COPY_DST` roots remain isolated
  within the frame.
- Closed a logical/physical capability leak in RenderGraph buffer preparation.
  ID-addressed uploads now require the current producer, a version-0 SSA node,
  logical `COPY_DST`, and a range within `BufferDesc::logical_size` before
  resolving pooled memory. GPU-only buffers still reuse compatible
  `COPY_DST`-capable and power-of-two-sized backings without inheriting their
  extra permissions or capacity. Prepare-time raw RDG buffer resolution is now
  crate-private, while public unmanaged uploads remain available for buffers
  whose physical handles are owned outside the graph. Custom prepare code must
  migrate RDG uploads to `PrepareContext::{write_buffer,with_buffer_write}` and
  bindings to `PrepareContext::build_bind_group(...).bind_buffer[_range]`.
- Fixed chained pure-forwarding contraction so a producer's originally captured
  resource ID follows every accepted forwarding edge to the final physical
  root. The compiler flattens the result back to one-hop aliases using retained
  scratch storage, preserving prepare/execute lookup cost and the warm
  zero-allocation compilation path.
- Fixed attachment initialization for full `replace` aliases. Depth targets now
  clear instead of loading undefined or pooled predecessor data, and color
  targets reject an explicit `Load` on the replacement's initializing write;
  later reads and content-preserving `mutate` aliases retain their load
  behavior without increasing `ResourceRecord` size. Pure-forward folding also
  preserves imported source roots whose producers may load their original
  backing.
- Fixed BasicForward frames configured with TAA, including runtime switches
  from HighFidelity. The renderer now resolves a path-effective camera before
  extraction, restoring the clean projection, view-projection, frustum, and
  zero jitter on the path that has no temporal resolve. BasicForward also stops
  planning or refreshing unused TAA history domains, allowing previously
  materialized color/depth banks to age out normally instead of remaining
  resident indefinitely.
- Fixed `Renderer::set_debug_view_mode` being overwritten by the next camera
  extraction. It is now a persistent, pre-initialization-safe renderer-wide
  override with an explicit clear operation. All frame consumers use one
  resolved camera snapshot, `RenderState` keeps only a diagnostic mirror, and
  BasicForward filters unsupported post-process debug modes while retaining
  material-attribute modes.
- Canonicalized main-material L1 pipeline keys so final-image and post-process
  debug modes share one cache entry. Albedo, roughness, and metalness remain
  distinct shader specializations, while switching texture-overlay views no
  longer causes redundant persistent L1 entries or L1-miss/L2-hit work.
- Fixed custom-hook blackboard cursor propagation across render paths and hook
  stages. Explicitly cleared depth no longer revives after HighFidelity
  post-processing or feeds depth debug views, inherited Hi-Z is invalidated
  when its source depth changes, and environment/atmosphere slot updates now
  reach later stages. The final Before hook must publish the required scene
  colour instead of silently falling back to an older ID.
- Reserved compilation of renderer-managed RenderGraphs for `FrameComposer`.
  Custom hooks may continue to declare passes and resources through their graph
  build view, but can no longer compile a partial topology before later hooks
  and renderer passes have been registered. Standalone graphs retain their
  public compile APIs.
- Restored `BeforePostProcess` custom-hook dispatch in the BasicForward render
  path. Hooks now receive the completed LDR scene colour before capture and
  presentation. Their returned scene colour feeds capture/presentation, while
  the full scene-colour/depth/Hi-Z cursor reaches `AfterPostProcess` hooks.
- Made persistent-texture materialization reject an uncompiled RenderGraph
  before cache rollback/finalization can mutate graph or history-registry
  state, preserving a recoverable build phase after the rejected call.

### Engineering & DX (Developer Experience)

- Aligned the current English and Chinese RenderGraph overview and guides with
  `wgpu` state-transition ownership, conditional post-effect construction,
  transient-pool reuse limits, custom-pass validation, clustered-light merge
  costs, and the pinned historical benchmark phase boundary.
- Documented the renderer-managed and standalone RenderGraph lifecycles,
  one-shot compile authority, non-owning external imports, transient
  materialization, `COPY_DST` alias restrictions, and transactional prepare
  uploads. Corrected attachment load semantics and stale public rustdoc links,
  with matching English and Chinese architecture guidance.
- Aligned the English and Chinese custom-pass guides and RenderGraph rustdoc
  with the current `add_custom_pass` API, both render-path blackboard
  contracts, headless presentation targets, and the frame-capture boundary.
- Added English and Chinese guides for the Gaussian runtime architecture,
  hybrid rendering, MGS/Streamed SOG deployment, Viewer navigation, and
  resource budgeting.
- Added conformance vectors for the current pre-release MGS schema, plus
  fixed-view quality, density, codec, streaming, shadow, and GPU-driven
  regression harnesses.
- Added `gpu_driven_forest`, `gpu_driven_lab`, `gaussian_lod_streaming`,
  `gaussian_reveal_gallery`, `gaussian_cinematic_reveal`,
  `gaussian_recomposition`, `gaussian_lighting`, and
  `gaussian_lego_lighting` reference examples.
- Removed the retired `demo_apps/mgs_host` local publishing prototype and its
  `host:*` npm commands. Hosting and publication services now belong to the
  independent `myth-gaussian-platform` repository; the Engine retains the
  standalone `gaussian_splatting_viewer` example.
- Isolated Gallery WebAssembly bundles per example to prevent generated
  `wasm-bindgen` snippet collisions, and suppressed localized MSVC linker noise
  in build diagnostics.

## v0.3.0

2026-07-31

v0.3.0 establishes a stable baseline for the work completed since v0.2.0. The opt-in 3D Gaussian Splatting API remains experimental and may continue to evolve in future minor releases.

### Major Changes
- Introduced **SSR (Screen Space Reflections)** as a first-class real-time reflection feature in Myth's high-fidelity renderer.
  - **Hierarchical Screen-Space Tracing:** Uses Hi-Z ray marching against the scene depth pyramid to trace glossy and mirror-like reflections efficiently.
  - **Spatiotemporal Stabilization:** Combines history reprojection, temporal accumulation, and roughness-aware spatial cleanup to reduce shimmer and preserve stable reflection energy.
  - **Scalable Quality Tiers:** Provides Low / Medium / High / Ultra presets that scale trace distance, ray budget, trace resolution, and denoiser cost across different hardware targets.
  - **Scene-Level Controls:** Exposed through `SsrSettings`, allowing per-scene enablement and tuning of intensity, distance, thickness, and denoising behaviour.
  - **Debugging & Validation Workflow:** Includes dedicated debug views together with the `examples/ssr_showroom.rs` reference scene for tuning and regression checks.

- Introduced **SSGI (Screen Space Global Illumination)** as a first-class real-time global illumination feature in Myth's high-fidelity renderer.
  - **Physically Plausible Indirect Lighting:** Adds diffuse bounce lighting to the post-lighting pipeline and merges the result back into HDR scene color through the RenderGraph.
  - **Efficient Screen-Space Ray Tracing:** Uses half-resolution Hi-Z ray marching together with blue-noise driven hemisphere sampling to estimate indirect radiance at low cost.
  - **Spatiotemporal Denoising:** Combines history reprojection, temporal accumulation, and multi-pass A-Trous wavelet filtering to stabilize 1-SPP indirect lighting and remove low-frequency blotches.
  - **Robust Hit Validation:** Includes thickness-aware hit rejection to reduce light leaking on thin surfaces and grazing-angle intersections.
  - **Scalable Quality Tiers:** Provides Low / Medium / High / Ultra presets to scale ray budget and denoiser cost across desktop and constrained hardware targets.

- Introduced a **procedural sky system** powered by a physically-based atmospheric scattering model (Hillaire 2020), enabling high-quality real-time sky rendering with procedural celestial bodies (sun, moon, and stars).
  - Added a `DayNightCycle` component for dynamic time progression, automatically syncing the trajectories of the sun, moon, and star field with scene parameters.

- Overhauled the **RenderGraph** from texture-only SSA tracking into a unified typed-resource system: buffers and textures now share dependency tracking, typed node handles, and transient power-of-two buffer pooling for compatible reuse.
  - Registered or imported resources used by 3D Gaussian Splatting, atmosphere baking, and PMREM/environment processing in the graph for dependency tracking; transient Gaussian scratch buffers use compatible pooled graph allocations.

- Introduced a unified cached bind-group assembly API across `PrepareContext` and `ExtractContext`, centered around a fluent builder plus `myth_bind_group!`. This removes repetitive wgpu boilerplate, unifies static and transient bind-group construction, and ensures that RDG buffer bindings clamp pooled physical allocations back to their logical resource sizes.

- Introduced **Clustered Shading (Forward+)** to reduce the local-light list evaluated by each shaded cluster. The GPU compute pipeline includes:
  - **Precise Light Culling:** High-accuracy view-space frustum vs. sphere intersection testing for reliable light assignment across the logarithmic depth grid.
  - **Bounded Index Allocation:** Uses a global atomic allocator and a configurable per-cluster budget, clamped when necessary to the available global index-buffer capacity.
  - **Parallel Compute:** Uses workgroup memory (`var<workgroup>`) and parallel workgroup execution for cluster assignment.
  - **Visual Profiling:** Added a `ClusterHeatmap` debug view to inspect light density and grid allocation in real-time.

- Introduced Experimental 3D Gaussian Splatting (3DGS) as a first-class rendering primitive behind the `3dgs` feature flag.
  - GPU Sorting: Radix-sort passes order visible splats for alpha compositing without a CPU-side sort.
  - Scene Graph & Post-Processing Integration: Gaussian clouds participate in the render state, scene graph, and High-Fidelity frame composition.
  - Asset Support: Load `.ply`, compressed `.npz` (via `gaussian-npz`), and SPZ v4 `NGSP` files (via `gaussian-spz`) through the async asset server.

### Breaking Changes / Upgrade Notes
- `AppHandler::compose_frame` was replaced by `AppHandler::render(&mut self, &mut Engine, &dyn Window)`. The default implementation calls `Engine::render_active_scene`; custom frame-graph users should call `Engine::compose_frame`, inject their passes, and finish with `FrameComposer::render`.
- `Renderer::begin_frame` now takes an owned `RenderCamera` rather than `&RenderCamera`. `Camera::extract_render_camera` now requires `&mut self` so it can consume one-frame camera-cut state used by temporal effects.
- Replaced `Scene::screen_space` with independent `Scene::ssss`, `Scene::ssr`, and `Scene::ssgi` settings. Use each setting's `set_enabled` method instead of `screen_space.enable_sss` / `screen_space.enable_ssr`.
- `Image::data` is no longer a public `Option<Vec<u8>>`. Read bytes through `Image::data()` or `Image::with_data(...)`; create streaming images with `Image::new_dynamic` and update asset-managed textures through `AssetServer::update_dynamic_texture`.
- `ToneMappingSettings::set_vignette_color` and `vignette_color` now use `Vec3` instead of `Vec4`. A separate final-display gamma control is available through `set_gamma` / `gamma`.
- Removed `RendererInitConfig::required_limits`; renderer initialization now requests the selected adapter's limits. The default `power_preference` changed from `HighPerformance` to `None`, so applications that require a discrete/high-performance adapter should set it explicitly.
- RenderGraph resource handles are now typed and versioned. Low-level code that accessed `TextureNodeId.0` must use `index()`; use `register_texture` / `register_buffer` and the generic `read`, `write`, `mutate`, or `replace` APIs for new graph code. Texture-specific compatibility helpers remain available.
- `FpsCounter` is no longer re-exported from `myth::utils`; it lives in the repository's `myth_dev_utils` support crate for examples and integration tests. Downstream crates should provide their own counter.

### Feature Flags
- The umbrella crate's default features are now `winit`, `gltf`, `http`, and the new `advanced_noise` feature. `advanced_noise` embeds the full blue-noise array used by stochastic rendering passes.
- `3dgs` enables the experimental Gaussian scene/rendering path and binary PLY loading. It is not enabled by default.
- `gaussian-npz` and `gaussian-spz` each imply `3dgs` and add the compressed NPZ and SPZ v4 loaders respectively.
- `egui` enables the optional `myth_egui` facade and Myth-native render-graph UI pass.
- Existing opt-in flags such as `debug_view`, `rdg_inspector`, and `gltf-meshopt` remain opt-in.

### Refactored / Changed
- Split egui support into a dedicated `myth_egui` crate with a Myth-native renderer and optional `myth/egui` facade, removing the examples' dependency on `egui-wgpu`.
  - Added stable Myth texture registration for egui via `UiPass::texture_id` / `UiPass::register_texture`, allowing `TextureHandle` values to be shown directly in egui while the backend keeps the GPU view and sampler synchronized.

- Removed the `compose_frame` method from `AppHandler` and narrowed its responsibility to providing only a high-level render trigger, with full render graph orchestration delegated to the `Engine`.
  > _Note: This simplifies `AppRunner` while giving applications an explicit render hook for frame composition. It also improves the extensibility of headless mode — `FrameComposer` can now be accessed directly to attach custom RenderGraph nodes (e.g., offline data extraction or custom compute passes), without being constrained by the window system lifecycle._

- Updated `RenderCamera` in `Renderer::begin_frame` and `ComposerContext` to be passed by value.
  > _Note: This clarifies the architectural intent of `RenderCamera` data as a transient snapshot and removes borrowing dependencies on local variables._

### Added
- Added `#[myth::main]` macro for ergonomic application entry point definition, unifying entry points across Native and WASM platforms.
- Added "dynamic image/texture" support via `Image::new_dynamic` and `AssetServer::update_dynamic_texture`. The update path reuses an existing buffer when the replacement byte length matches, supporting video frames, dynamic UI elements, and procedural textures.
- Added some custom material examples to the Gallery, showcasing the use of custom shader code and material definitions.
- Added some primitive geometry constructors to the API, such as `create_cone`, `create_cylinder`, `create_torus`, etc.
- Added `LIGHT_FLAG_IS_SUN`/`LIGHT_FLAG_IS_MOON` flags to mark celestial directional lights so punctual direct lighting can apply atmospheric transmittance.

### Fixed
- Fixed an issue of UnlitMaterial UV transform not taking effect.
- Fixed an issue causing conflicts in GPU resource ID allocation.
- Fixed SSR temporal jitter and strengthened its diagnostic/debug-view paths.
- Fixed glTF meshopt loading regressions.
- Hardened surface presentation/reconfiguration and egui frame lifecycle handling.

### Engineering & DX (Developer Experience)
* **[Build]** Replaced legacy shell/batch build scripts with a pure-Rust `cargo xtask` workflow, ensuring cross-platform consistency for WebAssembly compilation and Gallery generation.
* **[Gallery]** Redesigned the Gallery infrastructure to support examples and dynamic, parameter-driven standalone applications. Migrated complex examples such as `showcase` and `gltf_viewer` into standalone apps with independent builds, significantly reducing engine `dev-dependencies`.

## v0.2.0

Released 2026-04-07

### Major Changes
- Added a dedicated `myth_macros` crate for generating Material and GPU data structures. The previous complex declarative macros have been removed, making the creation of Materials and GPU data structs simpler and more ergonomic, with a more user-friendly API.
- Refactored the asynchronous asset loading system, introducing a “fire-and-forget” style, ergonomic API. All asynchronous loading logic is now fully handled internally by the engine.
- **Headless Rendering Mode**: Added support for offscreen rendering without a window surface (`Renderer.init_headless`). Ideal for server-side rendering, CI/CD testing, and offline video/image generation.
  - **Synchronous GPU Readback**: Introduced `Renderer.readback_pixels()` for simple, one-shot synchronous GPU-to-CPU pixel data extraction.
  - **Asynchronous Readback Stream**: Implemented `ReadbackStream`, a bounded ring-buffer pipeline for continuous frame readback, with non-blocking submission and an explicit blocking back-pressure option.
- Refactored the shader management and templating system. Shader code is now organized based on functional semantics and responsibility boundaries. The API entry point for creating shader programs has been consolidated and unified, and support has been added for loading custom shaders from external files.

### Added
- Added point light shadows, completing the final piece of the basic lighting system.
- Added a “debug_view” feature, enabling real-time inspection of material base textures (albedo, metalness, roughness) as well as in-frame buffers (depth, normal, SSAO, velocity, and more).
- `AssetServer::load_lut_texture` now supports both `.cube` and `.bin` LUT files, with automatic format detection based on file extension.

### Changes
- Updated a number of crates to latest versions.

### Fixed
- Fixed an issue that caused edge jittering of objects in TAA.

## v0.1.1

Released 2026-03-26

#### Changes
- Use `ehttp` instead of `reqwest`.
- Release python bindings package (`myth-py`) on PyPI.
- Update documentation.

## v0.1.0

Released 2026-03-25

### First release of `Myth Engine`.

Myth is a developer-friendly, high-performance 3D rendering engine written in Rust.

Inspired by the ergonomic simplicity of Three.js and built on the modern power of wgpu, Myth aims to bridge the gap between low-level graphics APIs and high-level game engines.

### Features

* **Core Architecture & Platform**
    * **Cross-platform core**: Native Windows, macOS, and Linux targets, plus WebGPU/WASM and Python bindings. Mobile targets are not part of the current verified support matrix.
    * **Modern Backend**: Built on **wgpu** across Vulkan, Metal, DX12, and WebGPU.
    * **SSA-based Render Graph**: A declarative, compiler-driven rendering architecture. You declare the topological needs, and the engine handles the rest:
        * **Dependency-driven ordering**: The graph orders declared producers and consumers; wgpu derives backend synchronization from recorded resource usage.
        * **Memory Aliasing**: Reuses compatible transient physical textures across logical passes when their lifetimes permit.
        * **Dead Pass Elimination**: Automatically culls rendering workloads.
        * **Arena-backed Per-Frame Rebuild**: Evaluates and compiles the DAG every frame using short-lived arena storage.

* **Advanced Rendering & Lighting**
    * **Physically Based Materials**: Robust PBR pipeline with Clearcoat, Iridescence, Transmission, Sheen, Anisotropy.
    * **Image-Based Lighting (IBL)** + **Dynamic Shadows (CSM)**.
    * **SSAO / SSSS / Skybox**.

* **Post-Processing & FX**
    * **HDR Pipeline** + **Bloom** + **Color Grading** + **TAA / FXAA / MSAA**.

* **Assets & Tooling**
    * **glTF 2.0 assets** including PBR materials, animations, and morph targets.
    * **Asynchronous Asset System** + **Embedded egui Inspector**.

## Diffs

- [Unreleased](https://github.com/panxinmiao/myth/compare/0.3.0...HEAD)
- [v0.3.0](https://github.com/panxinmiao/myth/compare/0.2.0...0.3.0)
- [v0.2.0](https://github.com/panxinmiao/myth/compare/0.1.1...0.2.0)
- [v0.1.1](https://github.com/panxinmiao/myth/compare/0.1.0...0.1.1)
- [v0.1.0](https://github.com/panxinmiao/myth/compare/0.0.1...0.1.0)
