# Gaussian Runtime Architecture & Roadmap

Myth's near-term goal is to build a high-quality, measurable, streaming-ready Gaussian runtime first, then let a second neural representation test and shape the shared abstraction. Static asset migration and the static source-page residency loop have now landed: format entry points and the render path use the paged, encoding-aware `GaussianAsset`, while the renderer-owned `GaussianRenderDomain` manages persistent GPU residency. Myth will not publish a broad `Neural*` public API today to cover representations it has not implemented.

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
    H --> I["Shared per-instance active workset<br/>one sort and one draw"]
    J["Next milestone: Streamed SOG<br/>lod-meta · tree · range fetch"] --> K["Node selection · CPU cache · LOD fallback"]
    K --> R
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

The resident pages available to one scene instance in the current frame append into one shared active workset, followed by one global depth sort and one draw. Pages are not sorted or blended independently. This workset has a separate per-instance capacity: the current defaults are four million splats on native targets and two million on WASM, further capped by the device's storage-buffer limits. Compact assets above that budget select a deterministic, evenly distributed subset before preprocess.

The current sort domain still ends at the scene-instance boundary. Overlapping Gaussian instances are ordered by their bounds centers, but their splats are not merged into one point-level global depth order. Transparency ordering is correct within one instance and across all of its pages; depth-interleaved instances can still show blending-order artifacts. A separate cross-instance sorting domain is needed in a later milestone.

This **active workset budget is not a file-format or load-count limit**. For example, a SOG with more than four million splats may be parsed by the static loader, while a single native instance preprocesses, sorts, and draws only as many splats as its per-frame budget allows.

### Static page residency and its boundary

`PersistentRenderWorld` now retains lightweight Gaussian instance authority: node handle, `GaussianCloudHandle`, visibility, and world matrix. Tracked Scene transform, visibility, and handle mutations incrementally refresh that authority, and scene switches retain it with the dormant RenderWorld domain. A static warm frame with no mutations no longer scans `scene.gaussian_clouds`. Scene remains the sole authority; RenderWorld captures no asset `Arc` or version.

The renderer-owned `GaussianRenderDomain` manages compact GPU source buffers by source identity and page id. Static pages for visible instances are requested nearest-first by page-center distance to the camera; misses obey cross-frame byte and internal residency-unit count budgets. The default GPU-source soft high watermark / upload budget per submitted frame is 512 MiB / 64 MiB on native targets and 192 MiB / 16 MiB on WASM. The first legal upload unit may exceed the byte budget to guarantee forward progress. Physical buffers shared by SH tables or SOG codebooks/palettes are charged only once.

Residency maintenance always uses elapsed-time TTL to retire expired units. Separately, after crossing the high watermark, deterministic LRU evicts units untouched by the submitted attempt toward a 75% low watermark. The submitted working set is never discarded merely to satisfy the soft budget, so telemetry may temporarily report `over_budget`. Source replacement, page upload, last-used age, eviction, and telemetry publish together only after successful queue submission. An abandoned graph attempt, failed surface acquisition, or unsubmitted prepare cannot mutate persistent state. RDG continues to own only the current-frame dependencies, passes, attempt owner, and transient workset.

`RendererSettings::gaussian_residency` exposes the GPU-source and per-frame upload budgets. `Renderer::gaussian_residency_stats()` reports resident/requested/missed/uploaded/deferred/evicted residency units and source bytes for the latest successful submission. A unit normally corresponds to one CPU page; the fully active indexed `MythPackedV1` fast path coalesces several CPU pages into one unit. Resident/evicted bytes are exact after physical-buffer deduplication, while requested/missed/uploaded/deferred bytes are budget-charge estimates. These values exclude allocator slack, the input archive, image-decode peak memory, and the transient active workset.

This loop is still not spatial LOD or network streaming. It currently has an instance-visibility gate and nearest-page-center priority, not page-frustum culling, projected-error selection, or parent fallback; every page of a visible static asset is eventually requested. The CPU also continues to own the complete static `GaussianAsset`. Static page residency therefore bounds GPU source residency, but it is not the out-of-core lifecycle required by Streamed SOG.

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

Official Streamed SOG must preserve its streaming semantics. It cannot degrade into “recursively download every file and create one static `GaussianAsset`.” The later implementation requires at least:

- parsing and validating `lod-meta.json`, the hierarchy tree, and node file/range mappings;
- selecting node requests by frustum, projected error, and budgets;
- HTTP range or subresource requests with cancellation, retries, and deduplication;
- CPU decode caching and parent fallback, reusing the existing GPU page residency and per-frame upload budgets;
- feeding leaf nodes directly into encoding-aware preprocess without a full-scene expanded copy.

Static SOG and Streamed SOG will share quantization, codebook, SH, and page-encoding logic while retaining different asset identities and lifecycles.

## 4. Dependencies and Parallelism

- **GPU-driven / Render World:** Static page residency now builds on stable `PersistentRenderWorld` instance authority and maintains its GPU lifecycle through successful-submission transactions. Streamed SOG can reuse this boundary without waiting for Rayon or forcing Gaussian data into the generic GPU Scene tables.
- **Rayon:** It is not a prerequisite for the format migration. Lock semantics down with conformance tests first, then parallelize measured hotspots in byte parsing, image decoding, and quantization conversion. Compact covariance expansion already runs on the GPU. Native builds can use Rayon for remaining CPU hotspots; WASM needs a separate worker, threading, and SIMD strategy.
- **General neural-rendering abstraction:** Do not publish it yet. Once a second representation is implemented, extract the actual common requirements for residency, camera-dependent preparation, temporal state, and composition.

## 5. Implementation Order

1. **Static asset migration (complete):** PLY, NPZ, SPZ, and SOG produce paged `GaussianAsset` directly; the renderer decodes each encoding on the GPU and uses one instance workset.
2. **Static residency loop (complete):** Retain RenderWorld instance authority and add submission-transactional GPU source-page residency, upload budgets, deduplicated physical-byte accounting, TTL/LRU eviction, and runtime telemetry.
3. **Streamed SOG (next milestone):** Add `lod-meta.json`/tree/range assets, request lifecycles, CPU caching, spatial node selection, LOD/parent fallback, and reuse the existing budgeted upload path.
4. **Performance loop:** Measure archive/image-decode peaks, transient workset cost, and end-to-end frame time, then use benchmarks to choose CPU parallelism, GPU decoding/sorting, compressed residency, and mobile fallback strategies.
5. **Second representation:** Test the shared boundary with a real implementation before defining Myth's neural-rendering infrastructure and public API.

## Related Documentation

- Use static Gaussian assets → [3DGS Hybrid Rendering](/advanced/3dgs-integration)
- Understand persistent scenes and frame composition → [Render Paths & Frame Composer](/architecture/rendering-pipeline)
- Understand per-frame resource dependencies → [Render Graph](/architecture/render-graph)
