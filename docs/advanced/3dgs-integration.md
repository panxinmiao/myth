# 3D Gaussian Splatting (3DGS) Hybrid Rendering

Myth integrates 3D Gaussian Splatting as a first-class rendering domain alongside the traditional polygonal PBR pipeline. The current release provides both a paged, encoding-aware static Gaussian pipeline and an out-of-core Streamed SOG runtime compatible with PlayCanvas / SuperSplat `lod-meta.json`. Both paths share GPU preprocess and persistent source-page residency.

## 1. Enabling 3DGS

`3dgs` enables the core data model, PLY loading, and rendering support. `3dgs-full` is the convenience entry point for every current 3DGS format and voxel-collision capability. Applications sensitive to build size can still enable only the formats they use:

```toml
myth-engine = {
    git = "...",
    branch = "main",
    features = ["3dgs-full"]
}
```

| Feature | Purpose |
| --- | --- |
| `3dgs` | Gaussian scene components, PLY loading, and rendering pipeline |
| `3dgs-full` | Complete 3DGS support, including NPZ, SPZ, SOG, and voxel collision |
| `3dgs-npz` | Compressed NPZ clouds |
| `3dgs-spz` | SPZ v4 clouds |
| `3dgs-sog` | Static and Streamed PlayCanvas / SuperSplat SOG v2 assets |
| `3dgs-voxel` | Compressed SplatTransform / PlayCanvas 1.1 voxel collision companions |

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

`3dgs-sog` accepts two static SOG v2 layouts and one streaming entry point:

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

Each page holds at most 65,536 splats by default. The renderer selects a GPU preprocess variant for each encoding and reconstructs quaternion, scale, covariance, and appearance data on the GPU. Compatible scene instances in one view append their available pages into the same camera-dependent workset, followed by one point-global sort and one indirect draw. Neither pages nor instances are sorted independently. Small, fully active indexed `MythPackedV1` assets that satisfy device limits may coalesce several CPU pages into one physical GPU upload/residency unit to preserve the fast path.

The original expanded `GaussianCloud`/`LegacyExpanded` path exists only for explicit programmatic compatibility, reference expansion, and conformance tools. `GaussianAsset::expand_for_reference()` recreates the complete roughly 128 B/splat CPU structure. It is expensive and must not be used in the normal loading or rendering path.

## 4. Point Count, Workset, and Residency Boundaries

There is no longer a SOG-specific one-million-native / 500,000-WASM splat limit. That old cap came from the removed expanded compatibility path and was never a SOG v2 format limit. The static SOG loader still validates archive bytes, compressed streams, image dimensions, and aggregate decoded-image bytes to prevent uncontrolled allocations. Those safety budgets are distinct from a point-count compatibility cap.

The renderer has a separate **per-view active workset budget**: the current defaults are four million splats on native targets and two million on WASM, further constrained by the device's storage-buffer capabilities. It limits the total preprocessed, sorted, and drawn by one compatible workset in a frame, not the number the asset loader can parse. A u64 global prefix distributes capacity exactly and deterministically across instances and pages, so multiple instances neither receive separate full budgets nor allocate separate projected/sort worksets.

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

The requester runs at most two global chunk jobs, retries failures twice, and supports logical cancellation, generation rejection of late results, and cooldown-based LRU eviction. CPU-cache defaults are 512 MiB native and 128 MiB WASM. `GaussianStreamSnapshot::stats()` also reports accepted-generation fetch/decode counts, encoded/compact bytes, wall time, failures, and logical cancellations; cancelled or late completions do not count as completed work. Camera selection combines frustum culling, nearest-AABB distance, FOV compensation, sparse LODs, and a scene-wide splat budget. A switch retains the old same-leaf level until every page of the replacement has committed to GPU residency. Internal tree nodes contain no splats, so fallback uses a coarser level of the same leaf rather than a parent node.

`RendererSettings::gaussian_streaming` exposes `lod_base_distance`, `lod_multiplier`, `behind_penalty`, and `scene_splat_budget`. Defaults are 5, 3, 1, and 0 respectively. A zero scene budget disables additional logical LOD balancing; the per-view active-workset and GPU-residency budgets remain active.

## 6. Hybrid Rendering Pipeline

Myth's 3DGS pipeline shares depth and color conventions with PBR frame composition:

1. **Depth occlusion:** Gaussian rasterization reads the depth buffer produced by opaque geometry, allowing meshes and Gaussian scenes to occlude one another correctly.
2. **Color space:** Linear assets accumulate directly in linear space. sRGB assets accumulate in the conventional 3DGS source space, then the composite pass unpremultiplies, converts to linear, and premultiplies again before shared Bloom and Tone Mapping. Gaussian instances with the same `color_space` share a globally sorted workset. Mixed input is split into compatible worksets and logs a warning while retaining the nearest workset's composite setting. Transparency order across different colour-space worksets remains a compatibility fallback, so production assets should normalize settings or use separate composition domains. The sRGB path applies each asset's `opacity_compensation` exponent.

## 7. Walk Collision and Controller

`3dgs-voxel` loads an official 1.1 `scene.voxel.json` with its same-stem `scene.voxel.bin`, or a distribution `scene.voxel.zip` containing exactly one same-stem pair, through `AssetServer::load_voxel_collision`. The runtime rejects unsafe paths, extra files, and mismatched pairs, then strictly validates metadata, exact binary length, 24-bit indices, and the breadth-first sparse voxel octree while retaining compressed nodes and bitmasks instead of expanding a dense grid. Native local JSON/BIN and ZIP source loaders write bounded chunks directly into the final `u32` node/leaf storage, so a complete `.voxel.bin` staging buffer is not resident beside the tree; HTTP/WASM archives are guarded by a total-byte limit first. The public borrowed `decode_voxel_collision` and streaming `decode_voxel_collision_archive` entry points serve callers that already own paired bytes or a ZIP reader. `CollisionQuery` keeps occupancy, raycast, and compatibility penetration operations. Controller-facing `CharacterCollisionQuery` adds an unambiguous capsule overlap where `Ok(None)` means clean, plus a continuous capsule cast with fraction, distance, and normal. Queries use a fixed 64-frame stack. Myth's character queries treat space outside `gridBounds` as solid to keep a character inside the finite collision domain. This is an intentional difference from current SuperSplat, whose ordinary collision treats out-of-bounds voxels as empty while its spawn check rejects out-of-bounds candidates. Click navigation uses a separate `raycast_occupied` operation that hits only actual occupied voxels and never mistakes the finite grid boundary for scene geometry.

Voxel 1.1 bounds are already in the PlayCanvas render frame, while Myth's Gaussian shader uses its own render-local frame. Do not treat them as identical. Compose `playcanvas_voxel_to_gaussian_render_local_transform()` with the Gaussian node transform:

```rust
let voxel_handle = engine
    .assets
    .load_voxel_collision_async("assets/3dgs/scene.voxel.json")
    .await?;
let voxel_asset = engine
    .assets
    .voxel_collisions
    .get(voxel_handle)
    .expect("the async voxel load completed");

// gaussian_node_to_world is the Affine3A world transform of the same Gaussian node.
let voxel_to_world = gaussian_node_to_world
    * playcanvas_voxel_to_gaussian_render_local_transform();
let world_query = TransformedCollision::new(voxel_asset.as_ref(), voxel_to_world)?;

let eye = Vec3::new(0.0, 1.6, 0.0);
let mut walk = WalkControls::new(eye, eye + Vec3::NEG_Z);
walk.spawn_near_voxel(&world_query, eye, VoxelWalkSpawnPolicy::default())?;

// Per frame: look_enabled is true only after the backend confirms cursor capture.
walk.update(camera_transform, &engine.input, &world_query, look_enabled, dt)?;
```

The adapter is a 180-degree Y rotation: PlayCanvas voxel 1.1 rotates the source PLY frame 180 degrees around Z, whereas Myth Gaussian render-local rotates it 180 degrees around X. `TransformedCollision` currently accepts only uniform scale, no shear, and transforms that keep local Y parallel to world Y, so sphere and vertical-capsule semantics cannot be silently distorted.

`WalkControls` uses a parameterized profile, fixed 60 Hz physics by default, and at most ten catch-up steps per display frame. It implements bounded multi-contact recovery, continuous sweep-and-slide, an explicit low-step transaction, ground snap, gravity, Space jumping, and `Grounded / Airborne / Stuck` state. A fixed tick commits only a final pose that passes the overlap check. If a tentative contact cannot be recovered locally, motion rolls back to the last-known-clean pose and becomes blocked instead of poisoning persistent state. The camera continues interpolating between fixed poses, so collision recovery does not introduce display-frame jumps. `spawn_near_voxel` searches the voxel lattice nearest-first inside a finite radius, requires real occupied floor under the complete footprint, bounds floor variation, checks final inflated-capsule clearance, and applies `max_search_samples` as a hard synchronous-work budget. Failure leaves current state and any previous reset spawn unchanged; success becomes the transactional `reset_to_spawn` pose. The default desktop map is WASD, Shift 2×, and Control 0.5×. Relative mouse input is consumed only after the application confirms cursor capture. Myth's nominal capsule has a 0.2 m radius and 1.7 m total height, with a 1.5 m eye height; the 0.015 m skin only expands collision queries. Character size, eye height, step, and speed remain configurable rather than becoming file-format constants.

`Camera::screen_ray` provides a platform-neutral unjittered world ray from physical pixels. `WalkTargetNavigator` converts a world-space destination into the same `WalkCommand` used by the keyboard, so Point-and-Go cannot bypass capsule collision, gravity, steps, or fixed-step transactions. The current navigator performs straight-line steering rather than navmesh pathfinding: a destination behind an obstacle completes as `Blocked`, while the controller remains in Walk.

The implementation adopts SuperSplat interaction conventions without presenting different physics models as one-to-one equivalents. This comparison follows the [SuperSplat viewer v1.22.4 Walk controller](https://github.com/playcanvas/supersplat-viewer/blob/main/src/cameras/walk-controller.ts):

| Behaviour | SuperSplat | Current Myth implementation |
| --- | --- | --- |
| Collision/grounding | Discrete move then overlap, five rays, 0.2 m hover and a spring | Continuous capsule CCD, explicit step and ground snap |
| Default camera height | 1.3 m eye offset plus 0.2 m hover, about 1.5 m in practice | 1.5 m eye height, no hover |
| Default movement | 4 m/s, ground/air gains 7/1 | 2 m/s, ground/air gains 7/1, configurable |
| Walk FOV | 90° | Example switches to 90° and restores the Orbit FOV on exit |
| Click movement | Voxel collision ray plus straight-line steering | Same; uses generic `Camera::screen_ray` and an occupied-only voxel ray |
| Spawn | 5 m voxel-lattice search with footprint support and headroom checks | Default 5 m voxel-lattice search plus complete capsule/bounds validation and an explicit work budget; failure retains Orbit |
| Out of bounds | Empty for normal collision, rejected for spawn | Solid for character queries |

`gaussian_splatting_viewer` is the unified manual surface for viewing Gaussian assets and exercising Walk. It treats the Gaussian and optional voxel collision as independent assets and never guesses a sidecar from the Gaussian filename. Start it natively with:

```powershell
cargo run --release --example gaussian_splatting_viewer --features 3dgs-full
```

Open or drop a Gaussian, then select an optional `.voxel.json` or `.voxel.zip` with the separate collision control. JSON requires the sibling `.voxel.bin` to be resolvable at the same path; ZIP is the self-contained form suited to single-file selection and distribution. Switching Gaussian assets exits Walk and clears the old sidecar so collision cannot silently mismatch the image; collision can also be removed explicitly.

Once collision is ready, choose `Choose Walk spawn on surface`, then click an occupied surface in the viewport. The Viewer adds eye height to the floor hit and performs a bounded nearby spawn search. Tab also attempts a quick entry near the current Orbit camera and leaves Orbit unchanged if it fails. Walk starts in `Point-and-Go`: left-clicking an occupied collision surface sets a destination, and holding Shift/Control while clicking selects 2×/0.5× travel. WASD/Space immediately cancels the automatic target and drives the same collision controller manually without implicitly locking the pointer; right-click enters `Direct` only after strict cursor lock succeeds. Escape releases the cursor and returns to Point-and-Go, R restores the last successful spawn, and Tab returns to Orbit. The current winit wiring treats synchronous success as captured only on native backends. Web `requestPointerLock()` returning does not mean the browser accepted the lock, and the asynchronous `pointerlockchange/error` lifecycle remains unwired, so Web continues to report the capability as unsupported rather than fabricating capture.

`gaussian_splatting` remains the egui-free rendering/performance benchmark. It reads explicit `MYTH_GAUSSIAN_VOXEL` and optional `MYTH_GAUSSIAN_WALK_SEED` only in the `MYTH_GAUSSIAN_PROBE=1` headless developer gate. The seed is a **world-space eye position** and belongs to scene/application policy; voxel 1.1 metadata does not retain SplatTransform's generation seed:

```powershell
$env:MYTH_GAUSSIAN_PROBE = '1'
$env:MYTH_GAUSSIAN_ASSET = 'E:\3dgs\[See the World] Castello di Buttrio.sog'
$env:MYTH_GAUSSIAN_VOXEL = 'E:\3dgs\[See the World] Castello di Buttrio.voxel.zip'
$env:MYTH_GAUSSIAN_WALK_SEED = '0.075,1.45,2.475'
cargo run --release --example gaussian_splatting --features '3dgs-npz,3dgs-sog,3dgs-voxel'
```

The real gate uses [Castello di Buttrio](https://superspl.at/scene/e28eaeaf) (CC BY 4.0): 8,119,332 splats, voxel 1.1, 5 cm resolution, 1,244,911 node words, and 1,350,220 leaf words. The SOG SHA-256 is `E61270AB3855F55751D13D03F491E83169D649DDDA794C82CF463003409E0E2B`; the voxel ZIP SHA-256 is `E49543C62B7DE065B3527988B83FCE3551FE9FC921F6D6F097AEF34F26B3C31F`. Its 10,380,524-byte binary produces a 9.900 MiB final tree. Native local JSON/BIN and ZIP readers retain only a 64 KiB I/O scratch buffer beside the final tree, excluding small ZIP-directory bookkeeping, rather than another complete binary. The headless gate loads the sidecar only after every Gaussian load/trace/readback measurement, then uses a small-radius search to validate the seed and coordinate adapter before executing a 1,800-fixed-tick path with multiple movement directions, turns, and jumps. Every tick asserts a clean capsule, and the gate requires meaningful displacement plus a real jump. It also samples a reachable destination from that proven path and requires Point-and-Go to finish as `Arrived` before reset validation. It cannot contaminate Gaussian performance samples and never starts a GUI.

Remaining work is an independent Web input slice (real browser sidecar URLs, `pointerlockchange/error`, tap/mobile input) plus a browser memory gate for sidecars near the 24-bit limit. Native Point-and-Go currently targets voxel collision only. Selecting visible Gaussian detail when a sidecar is missing or intentionally coarser requires a future unified scene-picking/Gaussian picker layer rather than a controller change. Complete-binary double residency is gone from Native/HTTP source loading; the hot query path and the two compact `Box<[u32]>` arrays in `VoxelCollisionAsset` remain unchanged.

## 8. Repeatable Performance and Streaming Trace

`gaussian_splatting` remains the windowed, egui-free example by default. On native targets, setting `MYTH_GAUSSIAN_PROBE=1` makes the same binary use a 1280×720 headless path with the real loader, scene extraction, RDG, GPU preprocess/sort/render, and final readback. Every wait phase has a deadline, and the process returns normally without posting window messages or calling `process::exit`. `0/false/no/off` all disable the probe.

```powershell
$env:MYTH_GAUSSIAN_PROBE = '1'
$env:MYTH_GAUSSIAN_ASSET = 'E:\3dgs\Apartment Pool'
$env:MYTH_GAUSSIAN_PROBE_WARMUP_FRAMES = '120'
$env:MYTH_GAUSSIAN_PROBE_TRACE_FRAMES = '600'
$env:MYTH_GAUSSIAN_PROBE_TIMEOUT_SECS = '120'
$env:MYTH_GAUSSIAN_PROBE_INSTANCES = '1'
$env:MYTH_GAUSSIAN_PROBE_GPU_SYNC_FRAMES = '4'
cargo run --release --example gaussian_splatting --features '3dgs-npz,3dgs-spz,3dgs-sog,rdg_bench_support'
Remove-Item Env:MYTH_GAUSSIAN_PROBE
```

The cold Streamed-SOG camera trace is paced at 60 Hz so fetch, decode, and LOD lifecycles receive realistic wall-clock progress. The warm trace restarts from the same far-camera sample with cached data. Static phases are unpaced. Settle waits for fetch/decode work to become idle and for the stream/residency snapshot to remain unchanged across several submitted frames, so permanently budget-deferred pages do not become a false timeout. By default a synchronous headless readback drains GPU work every four frames, keeping the in-flight window close to a normal swapchain. That synchronization is included in phase wall and CPU-active time, preventing a CPU submit loop from running ahead and manufacturing either an OOM or misleading FPS. `MYTH_GAUSSIAN_PROBE_GPU_SYNC_FRAMES=0` is only for strictly bounded diagnostics that intentionally compare CPU submission; it is not valid evidence for a GPU-regression conclusion.

Output separates coarse-ready/settle latency, CPU-active p50/p95/p99, asynchronous RDG GPU timings, **per-phase deltas** for retries/cancellations and fetch/decode bytes/time, and CPU/GPU source-residency peaks. The final validation readbacks both the visible-Gaussian frame and a frame with every cloud hidden; the run fails when Gaussian rendering contributes no changed pixels. `MYTH_GAUSSIAN_PROBE_INSTANCES` enables 2/8/32-instance global-workset stress, but single-instance baselines and multi-instance scaling must be compared separately. Values from different probe versions or synchronization intervals are not valid direct A/B samples.

## Next Steps

- Understand the boundary between static import, streaming assets, and the runtime → [Gaussian Runtime Architecture & Roadmap](/architecture/gaussian-runtime)
- Understand where 3DGS sits in a frame → [Render Paths & Frame Composer](/architecture/rendering-pipeline)
- Try the 3DGS demo live → [Gallery](https://panxinmiao.github.io/myth)
