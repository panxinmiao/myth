# Gaussian Runtime Architecture & Roadmap

Myth's near-term goal is to build a high-quality, measurable, streaming-ready Gaussian runtime first, then let a second neural representation test and shape the shared abstraction. Static asset migration, the Streamed SOG lifecycle, and source-page residency have now landed. Format entry points and the render path use encoding-aware pages, the renderer-owned `GaussianRenderDomain` manages persistent GPU residency, and a separate streaming sidecar owns manifests, requests, and the CPU cache. Myth will not publish a broad `Neural*` public API today to cover representations it has not implemented.

## 1. Architectural Boundaries

Format semantics, physical memory encodings, and the GPU runtime evolve along different axes. The current data flow is:

```mermaid
flowchart TB
    A["PLY · NPZ · SPZ adapters"] --> B["MythPackedV1 pages"]
    C["Static SOG v2 adapter"] --> D["SogV2Native pages"]
    E["Explicit compatibility/reference tools"] --> F["LegacyExpanded page"]
    B --> G["GaussianAsset<br/>semantic metadata + encoding-aware pages"]
    D --> G
    F --> G
    G --> R["GaussianRenderDomain<br/>submission-transactional source-page residency"]
    L["PersistentRenderWorld<br/>handle · visible · world matrix"] --> R
    R --> H["Encoding-specific GPU preprocess"]
    H --> I["Shared per-view compatible workset<br/>point-global sort and one draw"]
    J["Streamed SOG sidecar<br/>lod-meta · tree · chunk lifecycle"] --> K["Frustum · camera LOD · CPU cache<br/>same-leaf coarse fallback"]
    K --> R
    V["PlayCanvas voxel 1.1 companion"] --> Q["Compressed SVO<br/>allocation-free collision queries"]
```

### Source formats and physical encodings

Format adapters own byte acquisition, version and bounds validation, dequantization, and semantic conversion. They no longer force every format into the same 128 B/splat CPU structure. All current static loaders produce `GaussianAsset` directly, using a default page size of 65,536 splats:

- PLY, NPZ, and SPZ use Myth's `MythPackedV1`. Its geometry record stores an f32 position, compressed quaternion, and f16 scale/opacity. SH lives in a separate table sized for the actual degree; NPZ can also share an indexed SH table across pages.
- SOG uses `SogV2Native`. The CPU decodes only position to f32. Scale, quaternion, SH0, and higher-order SH labels remain compact streams, while codebooks and the SH palette are shared between pages.

Each format can therefore retain an appropriate physical layout while the renderer depends only on page metadata and supported encodings. SOG compatibility is measured against official PlayCanvas / SuperSplat output and conformance fixtures. Myth does not need to reproduce the JavaScript object model or make SOG the engine-wide internal format.

Counting encoded payload only (excluding small page metadata and allocator slack), directly indexed `MythPackedV1` uses 32/48/80/120 B per splat at SH degree 0/1/2/3, versus roughly 128 B per splat for the old expanded structure. Degree-3 PLY/SPZ therefore see only a modest resident reduction today, while lower-degree assets gain more. Indexed NPZ is approximately `28 × N + SH-stride × K` bytes when its appearance table is shared. SOG pages use 24 B per splat at degree 0 or 28 B with higher-order SH, plus one shared codebook/palette allocation, so large SOG assets usually gain the most. `GaussianAsset::resident_source_bytes()` reports and deduplicates these encoded payloads; it excludes the input archive, image-decode peak, upload staging, and per-frame GPU workset, so it is not total process RAM or VRAM.

### `GaussianAsset` and the explicit legacy path

`GaussianAsset` is the current runtime asset boundary. It unifies point count, bounds, SH degree, render settings, and ordered pages while allowing each page to choose its physical encoding. A CPU page is the default static-residency request unit, not an independent transparency domain. Small, fully active indexed `MythPackedV1` assets that satisfy device limits may coalesce several CPU pages into one physical GPU upload/residency unit to preserve the low-overhead fast path.

The original expanded `GaussianCloud` remains available for programmatic legacy data, compatibility tools, and semantic regression tests. It enters the runtime only through an explicit `LegacyExpanded` page. Likewise, `GaussianAsset::expand_for_reference()` exists for conformance, export, and debugging only. It recreates the complete roughly 128 B/splat CPU data and is not part of a loader or the normal rendering path.

Scene and handle APIs temporarily retain names such as `GaussianCloudHandle`, `gaussian_clouds`, and `add_gaussian_cloud` for naming and handle compatibility, but the payload stored behind those handles is now `GaussianAsset`. Existing raw `GaussianCloud` data must be converted explicitly with `GaussianAsset::from_legacy`.

### GPU preprocess and the active workset

The renderer requests source pages from a persistent residency domain and selects a GPU preprocess variant for `LegacyExpanded`, `MythPackedV1`, or `SogV2Native`. Compact quaternion, scale, covariance, and appearance data are expanded on the GPU into the `Splat2D` records needed for the current frame. Pages deferred by the upload budget do not enter preprocess in that frame and continue filling in across later successful submissions.

Compatible Gaussian instances in one view append their available pages into a camera-dependent `GaussianViewWorkset`, followed by one point-global depth sort and one indirect draw. Neither pages nor instances are sorted independently, so depth-interleaved instances now share one point sequence. The workset remains an RDG transient rather than entering `PersistentRenderWorld`, because `Splat2D` already contains screen projection, camera-dependent SH colour, and depth.

The complete view shares one hard workset cap: currently four million splats on native targets and two million on WASM, further constrained by device storage-buffer limits. The renderer totals candidates with a u64 logical prefix and distributes capacity exactly and deterministically across instances and pages. Multiple large instances therefore no longer receive separate four-million-splat projected/sort allocations, avoiding transient memory growth proportional to instance count.

The first compatibility key is accumulation colour space. Instances with the same colour space are globally sorted together. Mixed linear/sRGB input is split into multiple worksets and emits a one-time compatibility warning; transparency order across those worksets remains an explicit fallback until colour semantics or composition domains are unified.

This **active workset budget is not a file-format or load-count limit**. For example, a SOG with more than four million splats may still be parsed and streamed, while one native view preprocesses, sorts, and draws only as many splats as its per-frame workset budget allows.

### Static page residency and its boundary

`PersistentRenderWorld` now retains lightweight Gaussian instance authority: node handle, `GaussianCloudHandle`, visibility, and world matrix. Tracked Scene transform, visibility, and handle mutations incrementally refresh that authority, and scene switches retain it with the dormant RenderWorld domain. A static warm frame with no mutations no longer scans `scene.gaussian_clouds`. Scene remains the sole authority; RenderWorld captures no asset `Arc` or version.

The renderer-owned `GaussianRenderDomain` manages compact GPU source buffers by source identity and page id. Static pages for visible instances are requested nearest-first by page-center distance to the camera; misses obey cross-frame byte and internal residency-unit count budgets. The default GPU-source soft high watermark / upload budget per submitted frame is 512 MiB / 64 MiB on native targets and 192 MiB / 16 MiB on WASM. The first legal upload unit may exceed the byte budget to guarantee forward progress. Physical buffers shared by SH tables or SOG codebooks/palettes are charged only once.

Residency maintenance always uses elapsed-time TTL to retire expired units. Separately, after crossing the high watermark, deterministic LRU evicts units untouched by the submitted attempt toward a 75% low watermark. The submitted working set is never discarded merely to satisfy the soft budget, so telemetry may temporarily report `over_budget`. Source replacement, page upload, last-used age, eviction, and telemetry publish together only after successful queue submission. An abandoned graph attempt, failed surface acquisition, or unsubmitted prepare cannot mutate persistent state. RDG continues to own only the current-frame dependencies, passes, attempt owner, and transient workset.

`RendererSettings::gaussian_residency` exposes the GPU-source and per-frame upload budgets. `Renderer::gaussian_residency_stats()` reports resident/requested/missed/uploaded/deferred/evicted residency units and source bytes for the latest successful submission. A unit normally corresponds to one CPU page; the fully active indexed `MythPackedV1` fast path coalesces several CPU pages into one unit. Resident/evicted bytes are exact after physical-buffer deduplication, while requested/missed/uploaded/deferred bytes are budget-charge estimates. These values exclude allocator slack, the input archive, image-decode peak memory, and the transient active workset.

For **static assets**, this loop is still not spatial LOD or network streaming. It has an instance-visibility gate and nearest-page-center priority; every page of a visible static asset is eventually requested and the CPU keeps the complete `GaussianAsset`. Streamed SOG adds a separate out-of-core lifecycle above the same residency domain without changing static-format behavior.

## 2. Current Slice: Static SOG v2

The static SOG v2 path provides a strict, testable PlayCanvas / SuperSplat compatibility entry point:

- support bundled `.sog` and unpacked `meta.json` plus WebP/PNG streams;
- validate versions, counts, dimensions, file references, codebooks, and SH indices;
- decode means while preserving rotation, scale, opacity, and SH in the compact SOG representation;
- create paged `SogV2Native` assets directly and let GPU preprocess expand covariance and appearance;
- regress against fixtures produced by the official toolchain and build on both native and WASM targets.

The old one-million-native / 500,000-WASM splat compatibility caps have been removed; they were never limits of the SOG v2 format. The static loader still enforces safety budgets for archive size, individual and aggregate streams, image dimensions, and aggregate decoded-image bytes. “No format-specific point-count cap” therefore does not mean unbounded input is accepted.

This stage proves **format semantics, a compact asset entry point, encoding-aware rendering compatibility, and static GPU source-page residency**, not a complete out-of-core runtime. It accepts self-contained `.sog` archives or unpacked streams addressed by safe relative paths. It does not follow missing bundle entries to external URLs or allow metadata to inject absolute URLs. Data images must preserve their original 8-bit channels through lossless WebP or PNG.

## 3. Streamed SOG Has a Separate Lifecycle

Official Streamed SOG cannot degrade into “recursively download every file and create one static `GaussianAsset`.” `load_gaussian_sog(".../lod-meta.json")` now creates a metadata-only top-level asset plus an independent sidecar:

1. It strictly parses formal v1 manifests and also accepts the SuperSplat prerelease shape that omits `version`/`count`/`counts`. Tree structure, finite nested bounds, sparse LODs, contiguous per-chunk splat-index ranges, counts, and safe relative paths are validated before requests begin.
2. Bootstrap fetches only the optional environment and chunks needed by each leaf's coarsest representation. The top-level handle becomes loaded after that complete set decodes; finer data remains camera-driven.
3. Each `filenames[]` entry names a standard unpacked SOG v2 subresource. A range `offset` is a **decoded splat index**, never an HTTP byte offset. Myth fetches a whole chunk, matching the official pipeline, rather than inventing byte-range semantics.
4. A chunk decodes once into one compact `SogV2Native` asset and roughly 65K-splat physical pages. Every leaf/LOD range in that chunk is only a `(page, source_start, count)` interval view, sharing point streams and codebooks/palettes instead of allocating per-leaf copies.
5. The global requester runs at most two chunk jobs. Top-level URI/handles are deduplicated and each manifest keeps one state record per unique chunk, with priority, two retries, logical cancellation, generation rejection of late results, and a 100-update cooldown. Identical chunk URLs are not yet coalesced across different manifests. A transport may not physically abort before response headers arrive, so correctness never assumes immediate cancellation. `GaussianStreamStats` accumulates complete fetch/decode counts, encoded and compact decoded bytes, wall time, and failures only for accepted generations; logical cancellations are counted separately and late completions cannot contaminate the work totals.
6. Decoded chunks enter a global LRU (512 MiB native, 128 MiB WASM). Bootstrap chunks remain pinned; unused data becomes evictable only after cooldown and budget pressure. Removing or replacing the top-level handle cancels and prunes its sidecar.

In addition to current request/cache state, `GaussianStreamSnapshot::stats()` cumulatively reports completed chunk fetch/decode counts, encoded input bytes, decoded resident bytes, fetch/decode wall time, and distinct fetch-failure, decode-failure, and logical-cancellation counts. Bootstrap and camera-demand loads use the same accounting path. Work is published only after both source and request generations validate, so late completions from cancelled or replaced requests cannot pollute the totals.

The renderer chooses geometric LOD from nearest camera-to-leaf-AABB distance in source-local space, with FOV compensation, optional behind-camera penalty, frustum culling, sparse-level resolution, and a scene-wide splat budget that includes static Gaussian occupancy. Over budget, far leaves degrade first; with spare capacity, near leaves upgrade only when the complete finer level fits. Heavy leaf evaluation is cached for at most ten frames and periodically forced, preventing visibility from remaining stale after an in-place camera rotation.

Internal tree nodes contain no renderable data, so fallback does not draw a parent node. Each leaf retains an active range; a replacement becomes active only after all of its GPU source pages have committed, while the old same-leaf LOD continues rendering. If the active CPU chunk was evicted, the nearest ready coarser range in that leaf is preferred. The renderer also prefetches one actually available finer level. Environment data is requested and rendered unconditionally and, like PlayCanvas, is outside the logical LOD budget.

Static and Streamed SOG share quantization, codebooks, SH, page encoding, and GPU preprocess while keeping separate asset identities and CPU lifecycles. `GaussianAsset` remains the static-asset boundary; a streamed top-level asset stores semantic metadata only, and the sidecar snapshot lends physical chunk pages to the renderer per frame.

### Walk voxel boundary

Walk collision is not another `GaussianAsset` page encoding. `3dgs-voxel` retains the PlayCanvas/SplatTransform 1.1 JSON/BIN companion as an independent compressed `VoxelCollisionAsset` with its own handle/storage and directly accepts the official `.voxel.zip` as a strictly paired distribution container. Native local source loading writes bounded JSON/BIN or ZIP-entry chunks directly into the final node/leaf word arrays, avoiding complete encoded-binary plus word-tree double residency while retaining two compact `Box<[u32]>` query arrays. General `CollisionQuery` operations retain occupancy, near-first raycast, and penetration. Controller-facing `CharacterCollisionQuery` adds an unambiguous capsule overlap and continuous capsule cast with TOI and contact normal, while Point-and-Go uses an occupied-only ray that hits real voxel data. Every path traverses the compressed SVO directly instead of expanding a dense grid. Gaussian source residency, camera-dependent worksets, and navigation collision therefore keep independent lifecycles.

Format 1.1 bounds are in PlayCanvas render space. Myth applies the single `playcanvas_voxel_to_gaussian_render_local_transform()` before the Gaussian node-to-world transform. The runtime does not guess entity transforms and rejects non-uniform scale, shear, or vertical-axis tilt that would invalidate sphere/capsule semantics.

`myth_app::WalkControls` runs a parameterized character profile against a world-space query: fixed 60 Hz physics, at most ten catch-up steps per display frame, bounded multi-contact recovery, CCD sweep-and-slide, a transactional up/forward/down step, ground snap, gravity, and jumping. Each fixed tick commits only when the final capsule is clean. A local recovery failure rolls back as blocked motion; only a genuinely unresolvable entry state returns an error. State explicitly distinguishes `Grounded / Airborne / Stuck`. The voxel-specific spawn policy checks complete-footprint support, headroom, bounds, and the final capsule inside a finite lattice neighbourhood, with an explicit sample budget preventing pathological synchronous traversal. Failure changes neither the controller nor an older spawn; a successful pose supports transactional reset. Generic `Camera::screen_ray` and input-only `WalkTargetNavigator` convert click targets into the same `WalkCommand` without duplicating collision physics. Pointer lock, relative mouse motion, and focus-loss key release remain window/input capabilities; the controller does not depend on an asset format, handle, or window backend.

## 4. Dependencies and Parallelism

- **GPU-driven / Render World:** Static page residency now builds on stable `PersistentRenderWorld` instance authority and maintains its GPU lifecycle through successful-submission transactions. Streamed SOG can reuse this boundary without waiting for Rayon or forcing Gaussian data into the generic GPU Scene tables.
- **Rayon:** It is not a prerequisite for the format migration. Lock semantics down with conformance tests first, then parallelize measured hotspots in byte parsing, image decoding, and quantization conversion. Compact covariance expansion already runs on the GPU. Native builds can use Rayon for remaining CPU hotspots; WASM needs a separate worker, threading, and SIMD strategy.
- **General neural-rendering abstraction:** Do not publish it yet. Once a second representation is implemented, extract the actual common requirements for residency, camera-dependent preparation, temporal state, and composition.

## 5. Implementation Order

1. **Static asset migration (complete):** PLY, NPZ, SPZ, and SOG produce paged `GaussianAsset` directly; the renderer decodes each encoding on the GPU and uses one instance workset.
2. **Static residency loop (complete):** Retain RenderWorld instance authority and add submission-transactional GPU source-page residency, upload budgets, deduplicated physical-byte accounting, TTL/LRU eviction, and runtime telemetry.
3. **Streamed SOG foundation (complete):** Add `lod-meta.json`/tree/range semantics, bounded request lifecycles, a chunk-shared CPU cache, camera LOD, same-leaf coarse fallback, and budgeted GPU submission.
4. **Streaming performance loop (in progress):** A window-free, finite, naturally terminating real-asset camera trace now records accepted-generation fetch/decode bytes and time, and cross-instance rendering uses a per-view global workset. Remaining closure work includes an HTTP cold/warm cache matrix, browser/WASM traces, Hotel-scale stress, feeding workset capacity back into adaptive LOD, and mobile gates before choosing Rayon, Web Workers/SIMD, or deeper GPU decode/sort work.
5. **Walk (Native + real-asset slice complete):** Official voxel 1.1 JSON/BIN and `.voxel.zip`, Native bounded source decode without complete double residency, the coordinate adapter, allocation-free SVO traversal, continuous capsule casts, a transactional multi-contact controller, nearby spawn/reset, platform-neutral relative input/capture, generic screen rays, occupied-only picking, and Point-and-Go/Direct modes are available. `gaussian_splatting_viewer` owns optional-sidecar manual loading, spawn selection, and full interaction; `gaussian_splatting` retains only the rendering/performance benchmark and headless real-asset gate. The 8.1-million-splat Castello di Buttrio scene with its 5 cm voxel companion runs 1,800 fixed ticks in that gate with a clean-capsule assertion after every step. Every path-phase endpoint and sustained-stationary contact must also retain reverse and at least one diagonal escape, while a reachable target must finish as `Arrived`. Its same-protocol GPU trace remains compared with `88960c82`. Web still explicitly rejects capture that has not been confirmed through `pointerlockchange/error`. The next slice is browser sidecar URLs, the pointer-lock lifecycle, tap/mobile input, a Gaussian/scene picker, and a browser memory gate near the 24-bit sidecar limit.
6. **Second representation:** Test the shared boundary with a real implementation before defining Myth's neural-rendering infrastructure and public API.

## Related Documentation

- Use static Gaussian assets → [3DGS Hybrid Rendering](/advanced/3dgs-integration)
- Understand persistent scenes and frame composition → [Render Paths & Frame Composer](/architecture/rendering-pipeline)
- Understand per-frame resource dependencies → [Render Graph](/architecture/render-graph)
