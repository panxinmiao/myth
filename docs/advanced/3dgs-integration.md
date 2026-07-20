# 3D Gaussian Splatting (3DGS) Hybrid Rendering

Myth integrates 3D Gaussian Splatting as a first-class rendering domain alongside the traditional polygonal PBR pipeline. The current release provides both a paged, encoding-aware static Gaussian pipeline and an out-of-core Streamed SOG runtime compatible with PlayCanvas / SuperSplat `lod-meta.json`. Both paths share GPU preprocess and persistent source-page residency.

## 1. Enabling 3DGS

`3dgs` enables the core data model, PLY loading, and rendering support. Other file formats are separate features, so applications only need to enable the formats they use:

```toml
myth-engine = {
    git = "...",
    branch = "main",
    features = ["3dgs", "gaussian-npz", "gaussian-spz", "gaussian-sog"]
}
```

| Feature | Purpose |
| --- | --- |
| `3dgs` | Gaussian scene components, PLY loading, and rendering pipeline |
| `gaussian-npz` | Compressed NPZ clouds |
| `gaussian-spz` | SPZ v4 clouds |
| `gaussian-sog` | Static and Streamed PlayCanvas / SuperSplat SOG v2 assets |

## 2. Loading and Rendering

Loading through `AssetServer` returns a handle immediately. The parsed result enters asset storage when loading completes:

```rust
let npz_cloud = engine
    .assets
    .load_gaussian_npz("assets/3dgs/point_cloud.npz");
let spz_cloud = engine
    .assets
    .load_gaussian_spz("assets/3dgs/scene.spz");
let sog_cloud = engine
    .assets
    .load_gaussian_sog("assets/3dgs/scene.sog");
let streamed_cloud = engine
    .assets
    .load_gaussian_sog("assets/3dgs/city/lod-meta.json");

let node = scene.add_gaussian_cloud("gaussian_cloud", sog_cloud);
scene.edit_node(node).set_rotation_euler(
    std::f32::consts::FRAC_PI_2,
    0.0,
    0.0,
);
```

Use the async API when you need to wait for parsing to finish:

```rust
let handle = engine
    .assets
    .load_gaussian_sog_async("assets/3dgs/scene.sog")
    .await?;
```

`gaussian-sog` accepts two static SOG v2 layouts and one streaming entry point:

- a bundled `.sog` ZIP exported by SuperSplat;
- an unpacked `meta.json`, with its lossless WebP/PNG streams resolved relative to the metadata file. Local paths and HTTP/WASM asset sources use the same entry point.
- a Streamed SOG `lod-meta.json`, whose `filenames[]` subresources and WebP/PNG streams are loaded on camera demand. On native builds, the `gaussian_splatting` example also accepts its containing directory through `MYTH_GAUSSIAN_ASSET`.

For Streamed SOG, the top-level handle becomes loaded when the environment and coarsest-LOD bootstrap chunks are complete. This does not mean the whole scene has downloaded. The async entry point waits for the same renderable bootstrap boundary; finer levels continue streaming under renderer demand.

If the bytes are already in memory, call the low-level decoder directly. All low-level PLY, NPZ, SPZ, and SOG decoders now return a paged `GaussianAsset`:

```rust
use std::io::Cursor;

let asset = myth::load_gaussian_sog(Cursor::new(sog_bytes))?;
let handle = engine.assets.gaussian_assets().add(asset);
```

The low-level `load_gaussian_sog` function only decodes bundled `.sog` archives. Use `AssetServer` for an unpacked layout and its related streams. `gaussian_clouds`, `GaussianCloudHandle`, and `add_gaussian_cloud` are temporarily retained naming and handle compatibility APIs; the payload stored behind each handle is now `GaussianAsset`. Convert raw `GaussianCloud` data explicitly with `GaussianAsset::from_legacy`.

::: warning High-Fidelity Path Required
3DGS depends on a high-precision depth buffer and post-processing compositing. Explicitly use `RenderPath::HighFidelity` when initializing the `App`.
:::

## 3. `GaussianAsset` Memory and Render Model

Formats share the semantic and page interfaces of `GaussianAsset` without being forced into one physical memory layout:

| Source | Page encoding | Current representation |
| --- | --- | --- |
| PLY / SPZ | `MythPackedV1` | 24-byte compact geometry record plus an f16 appearance table sized for the actual SH degree |
| NPZ | `MythPackedV1` | Compact geometry, with an indexed SH table that can be shared across pages |
| SOG v2 | `SogV2Native` | f32 position; compact scale/quaternion/SH0/label streams, with codebooks/palette shared across pages |

Official SPZ v4 files with SH degree 4 can be loaded, but the current Myth shaders evaluate at most degree 3. The loader therefore warns and omits the highest `l=4` band while preserving degree 0–3 data.

Each page holds at most 65,536 splats by default. The renderer selects a GPU preprocess variant for each encoding and reconstructs quaternion, scale, covariance, and appearance data on the GPU. The resident pages available to one scene instance in the current frame append into the same active workset, followed by one global sort and one draw. Pages are not sorted or blended independently. Small, fully active indexed `MythPackedV1` assets that satisfy device limits may coalesce several CPU pages into one physical GPU upload/residency unit to preserve the fast path.

The original expanded `GaussianCloud`/`LegacyExpanded` path exists only for explicit programmatic compatibility, reference expansion, and conformance tools. `GaussianAsset::expand_for_reference()` recreates the complete roughly 128 B/splat CPU structure. It is expensive and must not be used in the normal loading or rendering path.

## 4. Point Count, Workset, and Residency Boundaries

There is no longer a SOG-specific one-million-native / 500,000-WASM splat limit. That old cap came from the removed expanded compatibility path and was never a SOG v2 format limit. The static SOG loader still validates archive bytes, compressed streams, image dimensions, and aggregate decoded-image bytes to prevent uncontrolled allocations. Those safety budgets are distinct from a point-count compatibility cap.

The renderer has a separate **per-instance active workset budget**: the current defaults are four million splats on native targets and two million on WASM, further constrained by the device's storage-buffer capabilities. It limits the number preprocessed, sorted, and drawn in one frame, not the number the asset loader can parse. Compact assets above the budget select a deterministic, evenly distributed subset.

::: info Static Residency and Streamed SOG Have Different Lifecycles
Static source pages are requested nearest-first, but the CPU owns the complete asset and all visible pages are eventually requested. Streamed SOG first performs leaf-AABB frustum culling and camera LOD, retaining only demand- and budget-controlled complete chunks in its CPU cache. Both paths then enter the same budgeted GPU source-page residency domain.
:::

`RendererSettings::gaussian_residency` exposes two independent controls: a soft budget for persistent compact GPU source buffers and a source-upload byte budget per submitted frame. Defaults are:

| Target | GPU-source soft budget | Upload budget per submitted frame |
| --- | ---: | ---: |
| Native | 512 MiB | 64 MiB |
| WASM | 192 MiB | 16 MiB |

The first legal upload unit may exceed the per-frame byte budget so a large page cannot stall forever. Elapsed-time TTL always retires expired units. Separately, after crossing the soft high watermark, deterministic LRU evicts units unused by the submitted attempt toward a 75% low watermark. It never discards the current submitted working set merely to satisfy the soft budget, so residency may temporarily remain over budget. Physical buffers shared by SH tables or SOG codebooks/palettes are charged only once.

Residency changes are submission-transactional: source replacement, upload, last-used age, eviction, and statistics publish only after successful queue submission. An abandoned graph attempt or failed surface acquisition cannot contaminate persistent state. `Renderer::gaussian_residency_stats()` reports resident/requested/missed/uploaded/deferred/evicted residency units and source bytes for the latest successful submission. A unit normally corresponds to one CPU page; fully active indexed `MythPackedV1` coalesces several CPU pages into one unit. Resident/evicted bytes are exact after physical-buffer deduplication, while requested/missed/uploaded/deferred bytes are budget-charge estimates. These statistics exclude the input archive, decode peak memory, allocator slack, and the transient active workset.

`PersistentRenderWorld` incrementally maintains each Gaussian scene instance's handle, visibility, and world matrix from Scene mutations and retains them with dormant scene domains. A static warm frame with no mutations therefore no longer scans `scene.gaussian_clouds`. Scene remains the sole authority; RenderWorld owns no Gaussian asset contents or versions.

## 5. SOG v2 Compatibility Boundary

The current static SOG v2 loader validates metadata versions, stream dimensions, palettes, and index ranges. It decodes means while preserving rotation, scale, opacity, SH data, and antialias settings in a compact `SogV2Native` asset. Self-contained `.sog` archives must contain every referenced stream. Unpacked metadata accepts safe relative paths only and does not follow absolute URLs or missing-bundle external fallbacks.

Official **Streamed SOG** is not “download a static SOG in full and then load it.” The current implementation parses formal v1 and SuperSplat prerelease `lod-meta.json`, fetches complete SOG chunk subresources, and interprets manifest `offset/count` as decoded splat-index intervals rather than HTTP byte ranges. One chunk produces one set of physical pages; all of its leaf/LOD intervals share those pages and their codebooks/palettes.

The requester runs at most two global chunk jobs, retries failures twice, and supports logical cancellation, generation rejection of late results, and cooldown-based LRU eviction. CPU-cache defaults are 512 MiB native and 128 MiB WASM. Camera selection combines frustum culling, nearest-AABB distance, FOV compensation, sparse LODs, and a scene-wide splat budget. A switch retains the old same-leaf level until every page of the replacement has committed to GPU residency. Internal tree nodes contain no splats, so fallback uses a coarser level of the same leaf rather than a parent node.

`RendererSettings::gaussian_streaming` exposes `lod_base_distance`, `lod_multiplier`, `behind_penalty`, and `scene_splat_budget`. Defaults are 5, 3, 1, and 0 respectively. A zero scene budget disables additional logical LOD balancing; the per-instance active-workset and GPU-residency budgets remain active.

## 6. Hybrid Rendering Pipeline

Myth's 3DGS pipeline shares depth and color conventions with PBR frame composition:

1. **Depth occlusion:** Gaussian rasterization reads the depth buffer produced by opaque geometry, allowing meshes and Gaussian scenes to occlude one another correctly.
2. **Color space:** Linear assets accumulate directly in linear space. sRGB assets accumulate in the conventional 3DGS source space, then the composite pass unpremultiplies, converts to linear, and premultiplies again before shared Bloom and Tone Mapping. All Gaussian clouds in the current frame's accumulation batch must use the same `color_space`; mixing them logs a warning and uses the first visible cloud's setting, so normalize the asset settings or split the composition batches. The sRGB path applies each asset's `opacity_compensation` exponent.

## Next Steps

- Understand the boundary between static import, streaming assets, and the runtime → [Gaussian Runtime Architecture & Roadmap](/architecture/gaussian-runtime)
- Understand where 3DGS sits in a frame → [Render Paths & Frame Composer](/architecture/rendering-pipeline)
- Try the 3DGS demo live → [Gallery](https://panxinmiao.github.io/myth)
