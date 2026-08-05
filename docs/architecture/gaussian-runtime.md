# Gaussian Runtime Architecture

Myth integrates 3D Gaussian Splatting as a distinct rendering domain alongside the traditional PBR pipeline. The runtime supports fully resident static assets, PlayCanvas Streamed SOG, and Myth Gaussian Stream (MGS), while sharing the same GPU preprocess, sorting, composition, and resource-budget mechanisms between them.

The current public boundary focuses on the Gaussian runtime. Myth will derive a general neural-rendering API from multiple working implementations only after a second neural representation has been integrated, avoiding an abstraction based on commonalities that have not yet been demonstrated.

## 1. Design Boundaries

Format semantics, CPU memory encodings, and GPU execution policy evolve independently:

- Format adapters own parsing, validation, and coordinate/attribute conversion.
- `GaussianAsset` provides shared semantic and paging interfaces while allowing pages to retain compact encodings suited to their source formats.
- The renderer selects GPU preprocess logic by page encoding and places the splats needed by the current view into a shared workset.
- Static and streamed assets share the GPU path but have different CPU lifecycles.

```mermaid
flowchart TB
    A["PLY · NPZ · SPZ"] --> B["MythPackedV1 pages"]
    C["Static SOG v2"] --> D["CodebookQ16 pages"]
    B --> E["GaussianAsset<br/>metadata + encoding-aware pages"]
    D --> E
    F["Streamed SOG manifest"] --> G["camera LOD + CPU chunk cache"]
    G --> H["streamed CodebookQ16 pages"]
    O["MGS manifest<br/>Loose or Packed Range transport"] --> P["camera demand + decoded-page cache"]
    P --> Q["MythPackedV1 or CodebookQ16 pages"]
    E --> I["GaussianRenderDomain<br/>persistent GPU source residency"]
    H --> I
    Q --> I
    J["PersistentRenderWorld<br/>handle · visibility · transform"] --> I
    I --> K["GPU preprocess"]
    K --> L["per-view workset<br/>global sort + indirect draw"]
    M["Voxel collision companion"] --> N["CollisionQuery · WalkControls"]
```

## 2. Assets and Physical Encodings

`GaussianAsset` stores point count, bounds, SH degree, rendering settings, and ordered pages. It is not a lowest-common-denominator structure that forces every file format into the same expanded layout.

- When loaded directly as source assets, PLY, NPZ, and SPZ use
  `MythPackedV1`, storing compact geometry and appearance data for the asset's
  actual SH degree.
- Static and streamed SOG use `CodebookQ16`, preserving the sharing relationships between quantized attributes, codebooks, and SH palettes.
- MGS `0.10` uses strict codec-tagged Page payloads and requires conservative
  finite-support bounds on every Representation. Those bounds let the runtime
  cull the selected LOD instead of retaining a Region-wide union. `myth-packed-v1` maps
  directly to `MythPackedV1`; `myth-block-position-q16-v1` is selected per
  Myth-native LOD Page with `myth-packed-v1` fallback and decodes to that same
  runtime layout; `myth-codebook-q16-v1` Page and table payloads decode to
  `CodebookQ16`.
  Page codec, lossless Resource encoding, and Loose/Packed transport are
  independent contracts. `codebook-q16-page-rans-v1`
  (`CodebookQ16PageRansV1`) may encode only Codebook-Q16 Page geometry, while
  `codebook-q16-table-rans-v1` (`CodebookQ16TableRansV1`) may encode only the
  coefficient Resource owned by a `myth-codebook-q16-v1` SharedTable. The
  runtime selects either native rANS decoder only from that validated owning
  context and binds reconstruction to the Page's `splatCount`/`shDegree` or
  the SharedTable's `entryCount`/`shDegree`. Using either encoding with a
  generic Resource or the other context is rejected. Page-rANS uses the
  current-only `MGSNPA13` v13 envelope with a fixed 74-byte header and 17 or
  19 dependency-ordered semantic streams. Both native encodings restore exact
  canonical bytes before the existing parser runs, so runtime Page, table,
  and GPU layouts do not change.
  Table-rANS v1 header byte 10 selects one complete-table transform: `0` is the
  reversible wrapping-byte RGB chain `[R, G-R, B-G]`, and `1` is absolute
  `[R, G, B]`; byte 11 is reserved zero. Authoring constructs both complete
  framed stream catalogs, performs predictor/raw/rANS14 selection per plane in
  each, and stores the shorter whole-table result, with RGB-chain winning an
  exact tie. Runtime rejects unknown selectors and has no separate legacy path.
- MGS remains a pre-release current-schema-only format. The runtime accepts
  only `0.10`. Schema 0.9 and every earlier asset are rejected, and there is no
  migration or compatibility path; assets must be recooked with the current
  toolchain when the schema changes.
- Expanded `GaussianCloud` is a CPU-only reference DTO and never enters the runtime page model directly. `GaussianCloud::try_pack_myth_packed_v1()` is the explicit adapter for existing covariance data; it decomposes covariance and quantizes the result. New programmatic producers should build `MythPackedV1` directly with `GaussianPackedV1Builder`.

The normal loading path does not construct fully expanded data and then recompress it. `GaussianAsset::expand_for_reference()` substantially increases CPU memory use and is intended only for export, debugging, or conformance validation.

SOG v2 source semantics are defined by PlayCanvas's
[format specification](https://developer.playcanvas.com/user-manual/gaussian-splatting/formats/sog/).
The MGS Page/table pair is Myth's independent repack, not a SOG wire format and
not endorsed by PlayCanvas. SplatTransform's
[MIT license](https://raw.githubusercontent.com/playcanvas/splat-transform/main/LICENSE)
does not license converted scene content; asset licensing remains an
independent Package and deployment concern.

Schema 0.10 promotes MGS-native Page rANS beside the existing MGS-native
SharedTable rANS encoding. They remain context-specific rather than selecting
one compressor for every MGS Resource. Future encodings remain possible, but
must preserve independent Page/Range access and pass the same Native/WASM size,
decode-time, peak-memory, and deterministic-authoring gates.

A page is a transfer unit between the CPU asset and GPU source residency, not an independent transparency layer. Small static assets that fit device limits may merge physical residency units to preserve a low-overhead fast path.

## 3. Render World, Residency, and Per-View Worksets

`PersistentRenderWorld` stores only each Gaussian instance's handle, visibility, and world transform. Asset contents and GPU buffers are managed by the renderer-owned `GaussianRenderDomain`, so the scene remains the sole authority for instance state and Render World does not need to retain asset copies.

Compact source pages remain resident on the GPU across frames. Upload and eviction are controlled by `RendererSettings::gaussian_residency`; new residency state is published only for successfully submitted frames. A failed or abandoned render-graph attempt cannot mutate persistent state.

Semantically compatible instances in the same view share a `GaussianViewWorkset`. The renderer performs one point-global sort and one indirect draw for the workset, correctly handling spatially interleaved splats from different pages or instances. Because the workset is camera-dependent, it remains an RDG transient rather than entering persistent Render World state.

`RendererSettings::gaussian_workset` sets the per-view limit requested by the application; the final capacity is also constrained by actual device limits. The number of points the runtime can load and the number it can preprocess, sort, and draw in one frame are therefore separate concepts.

Applications can inspect the latest successfully submitted state through these read-only snapshots:

- `Renderer::gaussian_residency_stats()`: persistent source residency, misses, uploads, deferrals, and evictions.
- `Renderer::gaussian_workset_stats()`: candidate and selected points, device capacity, dropped points, and utilization.

For MGS, `AssetServer::myth_gaussian_stream_snapshot()` exposes immutable
transport/cache state and aggregate RAII-demand work counts. Presentation is
renderer-owned: `Renderer::gaussian_streaming_presentation_stats()` normalizes
MGS and Streamed SOG and reports the active, desired, and intermediate
Representation for each submitted scene-instance Region, CPU/GPU readiness,
first submitted draw, and the `LoadingInitial`, `UploadingInitial`,
`Recovering`, `Refining`, `SingleLevel`, `PinnedCoarsest`, or `Settled`
lifecycle. During recovery, `active()` is the complete fallback actually
selected for submission, if one exists, while `transition_target()` identifies
the closure being restored. These are queue-submission facts, not blocking
GPU-completion or visible-pixel queries.

## 4. Static and Streamed Lifecycles

Static PLY, NPZ, SPZ, and SOG assets are fully retained by the CPU after loading. GPU pages may be uploaded and evicted incrementally under the configured budgets, but that does not turn a static asset into a network- or spatially streamed LOD asset.

PlayCanvas Streamed SOG has a separate out-of-core lifecycle:

1. `lod-meta.json` establishes the top-level semantic asset and loads the environment plus the coarsest renderable data for each leaf.
2. The top-level handle becomes loaded after bootstrap; finer LODs remain camera-driven.
3. Complete chunks are fetched, decoded, and reused under bounded concurrency and a CPU cache budget.
4. The renderer selects leaf LODs using the frustum, distance, FOV, and scene budget.
5. Until every GPU page for a new LOD is resident, the runtime continues drawing the old level for the same leaf to avoid holes during the transition.

Streamed SOG manifest `offset/count` values describe decoded splat ranges, not HTTP byte ranges. Multiple leaf/LOD ranges from one chunk share the same physical pages and appearance tables.

The Streamed SOG sub-policy of
`AssetServer::set_gaussian_streaming_resource_policy()` controls its decoded
chunk cache and logical chunk concurrency. Geometric LOD and the scene splat
budget are controlled through `RendererSettings::gaussian_lod`;
`StreamedSogSnapshot::stats()` exposes cumulative fetch, decode, cache, failure,
and cancellation information.

MGS provides Myth's format-independent out-of-core contract. A validated
`Region → Representation → Span → Page` graph preserves spatial and LOD
structure without exposing source chunk names to the renderer. Loose MGS uses
independent immutable resources; Packed `.mgs` binds the same resources to
authenticated HTTP byte ranges. AssetServer creates immutable, cloneable RAII
demands for individual Representation closures; the final lease release makes
their decoded Pages eligible for cache eviction. The renderer owns active and
target state per scene, camera, instance, and Region. It continues drawing and
protecting the old closure while the complete target is decoded and uploaded
with zero dispatches, then publishes the target only after a successful queue
submission and complete GPU-residency validation. A missing Page never
produces a partial Representation draw. Overlapping demand closures share
tables, decoded Pages, and GPU residency by source/Page identity.

The standard renderer plans both Streamed SOG and MGS from the camera and the
effective scene/device splat budget. Their source transports and CPU caches are
independent, but selected pages enter the same GPU residency and global
workset. `GaussianLodConstraint::Progressive` is the instance default: a newly
visible region starts at its coarsest authored Representation and refines one
stored tier per atomic switch. `Adaptive` targets the camera-optimal tier
directly, and `CoarsestOnly` pins an independently selected stream. Coarsening
may converge in one switch, and a single-level MGS naturally performs only one
transition.

MGS logical selection is view/instance-owned. Two nodes that share one handle
may independently use `Adaptive`, `Progressive`, or `CoarsestOnly`; two cameras
may also hold different active levels. This independence does not duplicate
physical data: overlapping Representation closures share the same decoded and
GPU-resident Pages. Hidden or removed instances release their view leases,
while stale inactive views are bounded by a runtime TTL.

## 5. Hybrid Rendering

The Gaussian pass reads the depth buffer produced by opaque geometry and composites before post-processing such as Bloom and Tone Mapping. Traditional meshes and Gaussian content therefore share the same depth and final colour pipeline.

`GaussianAppearanceEncoding::{Gamma22, Linear}` describes only the source encoding of fitted asset colours. A view independently selects its blend semantics through `GaussianCompositingDomain`. The default `ReferenceEncoded` converts every instance to gamma-2.2, blends one globally sorted Gaussian layer, and resolves that complete layer to linear premultiplied HDR. `LinearLight` instead converts each splat to scene-linear light during preprocess for HDR, fog, and relighting.

The compositing domain is a view contract, not a per-asset workset category. Both modes therefore retain one workset, one point-global sort, and one indirect draw; the old split that lost ordering across colour spaces is not restored. `ReferenceEncoded` guarantees the training-style blend within the Gaussian layer. Exact display-referred composition against an arbitrary HDR background would require a later background-aware resolve.

## 6. Independent Relighting Proxy Boundary

A relighting companion is an ordinary glTF/GLB mesh, not a Gaussian page encoding. The Scene records which mesh nodes form the proxy. A dedicated RDG pass renders those nodes with standard Physical materials, lights, IBL, and shadows into screen-aligned linear HDR plus coverage, then modulates the Gaussian layer after it resolves to linear premultiplied HDR. This does not change Gaussian asset, residency, or global-sort identity.

When relighting is disabled, has zero strength, or has no drawable proxy, RDG creates no proxy pass, render target, or relighting composite variant. Pairing proxy and Gaussian URIs, transforms, and semantic roles belongs to a higher-level scene or asset package.

## 7. Independent Voxel and Walk Boundary

Walk collision is not another Gaussian page encoding. A PlayCanvas/SplatTransform voxel 1.1 companion is loaded as an independent `VoxelCollisionAsset`, retains its compressed sparse voxel octree, and is consumed through `CollisionQuery`, `CharacterCollisionQuery`, and `WalkControls`.

Voxel data is expressed in the PlayCanvas render frame. Applications compose `Gaussian node transform * playcanvas_voxel_to_gaussian_render_local_transform()`; this companion adapter maps directly into the canonical render-local frame shared with rendering and does not depend on the asset's decoded source basis. Character collision currently accepts only uniform scale, no shear, and transforms that preserve the vertical axis, maintaining sphere/capsule query semantics.

This separation gives visual assets, camera-dependent Gaussian worksets, and navigation collision independent lifecycles. It also lets applications replace the controller or collision source without changing the Gaussian resource model.

## 8. Extension Principles

Future capabilities should build on the current stable boundaries:

- A new file format can introduce a new page encoding without changing the scene API.
- A relighting proxy can evolve independently without changing streaming identity.
- Offline tooling can package voxel and relighting companions and add new page
  codecs without changing runtime selection semantics. Authoring providers and
  quality policy belong to the independent
  [Myth Gaussian Toolchain](https://panxinmiao.github.io/myth-gaussian-toolchain/).
- A second neural representation should first be integrated as a real implementation; only then should shared residency, camera preparation, temporal-state, and composition interfaces be promoted into general abstractions.

## Related Documentation

- Load and configure Gaussian assets → [3DGS Hybrid Rendering](/advanced/3dgs-integration)
- Build and deploy MGS and Gaussian Packages → [Myth Gaussian](https://panxinmiao.github.io/myth-gaussian-toolchain/)
- Understand persistent scenes and frame composition → [Render Paths & Frame Composer](/architecture/rendering-pipeline)
- Understand per-frame resource dependencies → [Render Graph](/architecture/render-graph)
