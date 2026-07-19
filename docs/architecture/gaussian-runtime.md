# Gaussian Runtime Architecture & Roadmap

Myth's near-term goal is to build a high-quality, measurable, streaming-ready Gaussian runtime first, then let a second neural representation test and shape the shared abstraction. Myth will not publish a broad `Neural*` public API today to cover representations it has not implemented.

## 1. Architectural Boundaries

Format compatibility, the in-memory model, and the GPU runtime evolve along different axes and must remain separate layers:

```mermaid
flowchart TB
    A["Static format adapters<br/>NPZ · SPZ · SOG v2"] --> B["GaussianCloud<br/>current compatibility adapter"]
    B --> C["GaussianRenderDomain<br/>planned specialized runtime"]
    D["Streamed SOG asset<br/>manifest · tree · range fetch"] --> C
    C --> E["PersistentRenderWorld<br/>persistent GPU entities and resources"]
    C --> F["RDG<br/>per-frame dependencies, passes, and transient resources"]
```

### Source-format layer

Format adapters own byte acquisition, version and bounds validation, dequantization, and semantic conversion. NPZ, SPZ, static SOG, and future Streamed SOG may share mathematical primitives, but their file layouts must not leak into rendering APIs.

SOG compatibility is measured against official PlayCanvas / SuperSplat output and conformance fixtures. Myth may use a different internal GPU layout; it does not need to reproduce the JavaScript object model.

### `GaussianCloud` compatibility layer

`GaussianCloud` is the current compatibility adapter between static loaders and the existing rendering path. It works well for fully resident small and medium clouds, but it must not become the permanent ABI of the streaming runtime. Expanding every node into one CPU vector discards LOD, chunk, source-range, and residency information while increasing peak memory.

The current SOG entry point therefore uses a conservative fully-resident budget: at most one million splats on native targets and 500,000 on WASM. This comes from `GaussianCloud`'s fixed 128 B/splat expansion and today's single-storage-buffer upload path; it is not a SOG v2 format limit. The adapter also rejects extreme scales that cannot fit the existing f16 covariance ABI. Paging, compact residency, and a wider dynamic range belong in the later runtime.

### `GaussianRenderDomain` runtime layer

The planned `GaussianRenderDomain` owns Gaussian-specific persistent state: GPU pages, node residency, visibility and LOD, sorting, upload budgets, material/SH variants, and draw preparation. It sits on `PersistentRenderWorld`, preserving stable entity identity and resources across frames. RDG expresses only the current frame's dependencies, passes, and transient resources.

This boundary lets Gaussian rendering reuse GPU-driven and Render World infrastructure without pushing Gaussian sorting and streaming policy into general scene types.

## 2. First Slice: Static SOG v2

The first stage establishes a strict, testable PlayCanvas / SuperSplat compatibility path:

- support bundled `.sog` and unpacked `meta.json` + WebP streams;
- validate versions, counts, dimensions, file references, codebooks, and SH indices;
- decode means, rotation, scale, opacity, SH data, and antialias semantics;
- enter the existing scene and rendering path through `GaussianCloud`;
- regress against a fixture produced by the official toolchain and build on both native and WASM targets.

This stage proves **format semantics and asset-entry compatibility**, not a complete out-of-core runtime.

The first slice accepts self-contained `.sog` archives or unpacked streams addressed by safe relative paths. It does not follow missing bundle entries to external URLs or allow metadata to inject absolute URLs. Data images must preserve their raw 8-bit channels through lossless WebP or PNG.

## 3. Streamed SOG Is a Separate Asset Type

Official Streamed SOG must preserve its streaming semantics. It cannot degrade into “recursively download every file and create one `GaussianCloud`.” The later implementation requires at least:

- parsing and validating `lod-meta.json`, the hierarchy tree, and node file/range mappings;
- selecting node requests by frustum, projected error, and budgets;
- HTTP range or subresource requests with cancellation, retries, and deduplication;
- CPU decode caching, GPU page residency, per-frame upload budgets, and parent fallback;
- decoding and uploading leaf nodes directly into `GaussianRenderDomain` without a full-scene expanded copy.

Static SOG and Streamed SOG will share quantization, codebook, SH, and covariance-building logic, while retaining different asset identities and lifecycles.

## 4. Dependencies and Parallelism

- **GPU-driven / Render World:** Static format work can progress alongside them. Persistent residency and GPU-driven submission in `GaussianRenderDomain` should build on a stable `PersistentRenderWorld` baseline.
- **Rayon:** It is not a prerequisite for starting SOG compatibility. Lock semantics down with conformance tests first, then parallelize measured hotspots such as decoding, dequantization, covariance construction, and sorting. Native builds can use Rayon; WASM needs a separate worker, threading, and SIMD strategy rather than assuming equivalent main-thread parallelism.
- **General neural-rendering abstraction:** Do not publish it yet. Once a second representation is implemented, extract the actual common requirements for residency, camera-dependent preparation, temporal state, and composition.

## 5. Implementation Order

1. **SOG v2 conformance:** Complete bundled/unpacked static import, error boundaries, and native/WASM validation.
2. **Static `GaussianRenderDomain`:** Move fully resident clouds into persistent GPU state and define upload, visibility, sorting, and submission boundaries.
3. **Streamed SOG:** Add manifest/tree/range assets, node selection, caching, and budgeted uploads.
4. **Performance loop:** Use benchmarks to choose CPU parallelism, GPU decoding/sorting, compressed residency, and mobile fallback strategies.
5. **Second representation:** Test the shared boundary with a real implementation before defining Myth's neural-rendering infrastructure and public API.

## Related Documentation

- Use static Gaussian assets → [3DGS Hybrid Rendering](/advanced/3dgs-integration)
- Understand persistent scenes and frame composition → [Render Paths & Frame Composer](/architecture/rendering-pipeline)
- Understand per-frame resource dependencies → [Render Graph](/architecture/render-graph)
