# 3D Gaussian Splatting (3DGS) Hybrid Rendering

Myth integrates 3D Gaussian Splatting as a first-class rendering domain alongside the traditional polygonal PBR pipeline. The current release supports paged static assets, PlayCanvas / SuperSplat Streamed SOG, native Myth Gaussian Stream (MGS), experience Packages, GPU source residency, and optional voxel collision companions for First Person navigation.

## 1. Enabling 3DGS

`3dgs` enables the core data model, PLY loading, and rendering support. Most applications can use `3dgs-full`, which includes every format, voxel collision, and glTF/meshopt proxy capability:

```toml
myth-engine = {
    git = "...",
    branch = "main",
    features = ["3dgs-full"]
}
```

Applications sensitive to build size can enable only the formats they need:

| Feature | Purpose |
| --- | --- |
| `3dgs` | Gaussian scene components, PLY loading, and rendering pipeline |
| `3dgs-full` | Complete NPZ, SPZ, SOG, voxel-collision, and glTF/meshopt proxy support |
| `3dgs-npz` | NPZ Gaussian assets |
| `3dgs-spz` | SPZ v4 Gaussian assets |
| `3dgs-sog` | Static SOG v2 and Streamed SOG |
| `3dgs-voxel` | PlayCanvas/SplatTransform voxel 1.1 companions |

## 2. Supported Formats and Loading

| Entry point | Feature | Loading behaviour |
| --- | --- | --- |
| `.ply` | `3dgs` | Static, paged `GaussianAsset` |
| `.npz` | `3dgs-npz` | Static, paged `GaussianAsset` |
| `.spz` | `3dgs-spz` | Static, paged `GaussianAsset` |
| `.sog` | `3dgs-sog` | Self-contained static SOG v2 |
| `meta.json` | `3dgs-sog` | Unpacked static SOG v2; associated WebP/PNG streams resolve relatively |
| `lod-meta.json` | `3dgs-sog` | Camera-driven Streamed SOG |
| `.myth-gaussian-stream.json` | `3dgs` | Loose, pageable Myth Gaussian Stream |
| `.mgs` | `3dgs` | Packed, HTTP Range-addressable Myth Gaussian Stream |
| `.myth-gaussian.json` | `3dgs` | Gaussian Package with visual, views, companions, legal metadata, and provenance |
| `.voxel.json` + `.voxel.bin` | `3dgs-voxel` | Voxel 1.1 collision companion |
| `.voxel.zip` | `3dgs-voxel` | Self-contained voxel 1.1 companion |

Loading through `AssetServer` returns a handle immediately. The parsed result enters asset storage automatically when loading completes:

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

let node = scene.add_gaussian_asset("gaussian_cloud", sog_cloud);
scene.edit_node(node).set_rotation_euler(
    std::f32::consts::FRAC_PI_2,
    0.0,
    0.0,
);
```

Use the async entry point when you need to wait until the asset is usable:

```rust
let handle = engine
    .assets
    .load_gaussian_sog_async("assets/3dgs/scene.sog")
    .await?;
```

For Streamed SOG, loaded means that the environment and coarsest renderable bootstrap are ready, not that the entire scene has downloaded. The renderer continues requesting finer LODs.

MGS and Package entry points are asynchronous because bootstrap integrity and
companion bindings must settle before use:

```rust
let cloud = engine
    .assets
    .load_myth_gaussian_stream_async("assets/3dgs/city.mgs")
    .await?;
let package = engine
    .assets
    .load_gaussian_package_async("assets/3dgs/city.myth-gaussian.json")
    .await?;
let node = scene.add_gaussian_asset("packaged_city", package.visual());
```

`load_gaussian_package_async` performs a bounded manifest read, resolves only
catalog-declared resources, and returns the visual plus typed companion
bindings. Static and Loose resources are length- and SHA-256-checked before
decode. Packed MGS authenticates the container index first, then verifies each
logical payload as its byte range is fetched; first render does not require a
whole-container download.

See the independent [Myth Gaussian documentation](https://panxinmiao.github.io/myth-gaussian-toolchain/)
for the Region/Representation/Page wire contract, Gaussian Package schema,
source preparation, cooking, and deployment.

If the bytes are already in memory, call the low-level decoder directly:

```rust
use std::io::Cursor;

let asset = myth::load_gaussian_sog(Cursor::new(sog_bytes))?;
let handle = engine.assets.gaussian_assets.add(asset);
```

The low-level `load_gaussian_sog` function decodes only a self-contained `.sog`; unpacked SOG requires `AssetServer` to resolve associated resources. An expanded CPU-reference `GaussianCloud` is not renderable directly: consume it with `GaussianCloud::try_pack_myth_packed_v1()`. This adapter decomposes covariance and quantizes rotation, scale, and opacity, so new programmatic producers should prefer `GaussianPackedV1Builder`.

::: warning Use the HighFidelity Render Path
3DGS depends on high-precision depth and correct post-processing composition. Initialize the `App` with `RenderPath::HighFidelity`.
:::

## 3. Memory and Rendering Model

All formats share the semantic and paging interfaces of `GaussianAsset` without being forced into one physical memory layout:

- PLY, NPZ, and SPZ use the compact `MythPackedV1` encoding.
- SOG loads directly into `CodebookQ16`, preserving its quantized data,
  codebooks, and SH palettes. MGS can carry this Myth-owned encoding directly.
- Expanded `GaussianCloud` data remains a CPU reference/export representation and must pass through the explicit PackedV1 adapter before entering the runtime.

The normal loading path does not first expand data into a complete `GaussianCloud`. `GaussianAsset::expand_for_reference()` creates costly expanded CPU data and should not be used during normal loading or on a per-frame path.

The renderer prepares covariance and appearance on the GPU. Semantically compatible instances in one view share a per-view workset, one point-global depth sort, and one indirect draw. The Gaussian pass uses the opaque-geometry depth buffer and composites before Bloom and Tone Mapping.

`GaussianAppearanceEncoding::{Gamma22, Linear}` records how an asset's fitted colours are encoded. This is independent from the view-wide blend domain selected by `RendererSettings::gaussian_compositing_domain`:

- The default `ReferenceEncoded` mode blends the Gaussian layer in gamma-2.2 space, then resolves the complete layer to linear premultiplied HDR. This better preserves the appearance learned by classic 3DGS pipelines that train directly against JPEG/PNG values.
- `LinearLight` converts each splat to scene-linear light during preprocess. Use it for HDR, fog, relighting, or scenes that prioritize physically coherent composition.

Both modes first convert every visible asset into one view domain, so mixed source encodings still share one workset, one point-global sort, and one indirect draw.

SPZ v4 can declare SH degree 4, but current Myth shaders evaluate at most degree 3. The loader warns and omits the `l=4` band while preserving degree 0–3 data.

An SPZ file without a concrete coordinate tag defaults to the official RUB convention. If the file is known to come from a SplatTransform workflow that omitted the tag while retaining raw RDF values, select that compatibility policy explicitly:

```rust
let options = myth::SpzLoadOptions {
    untagged_source_frame: myth::SpzUntaggedSourceFrame::SplatTransformRawRdf,
};
let cloud = engine
    .assets
    .load_gaussian_spz_with_options("assets/3dgs/raw-rdf.spz", options);
```

This option does not auto-detect a coordinate frame. A valid Adobe coordinate-system extension in the file always takes precedence; contradictory or malformed extension metadata fails loading. Production source-policy requirements belong to the [Myth Gaussian authoring guide](https://panxinmiao.github.io/myth-gaussian-toolchain/advanced/gaussian-streaming-format).

## 4. Point Count and Resource Budgets

Myth has no SOG-specific one-million- or 500,000-splat limit. Loaded point count and the per-frame workset are separate boundaries: a large asset can be parsed or streamed successfully while the renderer selects only the splats that fit the device and application budgets for the current frame.

Static SOG still enforces byte-safety limits to prevent malicious or malformed input from causing unbounded allocation:

- Per encoded stream: 64 MiB;
- All encoded streams combined: 128 MiB;
- All decoded images combined: 256 MiB;
- Self-contained archive: 256 MiB on Native, 128 MiB on WASM.

Default runtime budgets are:

| Target | Active splats per view | GPU source soft budget | Upload budget per submitted frame | Streamed SOG CPU cache | MGS CPU cache |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native | 4,000,000 | 512 MiB | 64 MiB | 512 MiB | 512 MiB |
| WASM | 2,000,000 | 192 MiB | 16 MiB | 128 MiB | 256 MiB |

The GPU and CPU cache values are soft runtime budgets; the current visible workset or bootstrap data may temporarily exceed them to guarantee forward progress. Final per-view capacity is always intersected with device storage-buffer and compute limits.

Public configuration entry points:

- `RendererSettings::gaussian_workset`: per-view splat limit.
- `RendererSettings::gaussian_residency`: persistent GPU source budget and per-frame upload budget.
- `RendererSettings::gaussian_lod`: MGS target screen-space error, fallback distance bands, behind-camera penalty, and scene splat budget.
- `AssetServer::set_gaussian_streaming_resource_policy()`: one resource-policy entry point with explicit `mgs` and, when enabled, `streamed_sog` sub-policies. The complete value is validated before either sub-policy is applied.

MGS and Streamed SOG retain independent cache accounting and eviction
semantics. Their sub-policy budgets are separate soft limits, not shares of
one physical cache. Streamed SOG logical chunk concurrency is valid in
`1..=32` and defaults to 2.

Public statistics entry points:

- `Renderer::gaussian_workset_stats()`;
- `Renderer::gaussian_residency_stats()`;
- `AssetServer::streamed_sog_snapshot(handle)?.stats()`.
- `AssetServer::myth_gaussian_stream_snapshot(handle)?.stats()`.

Streamed SOG source-byte statistics exclude the input archive, image-decoding peak, allocator slack, and the per-view transient workset. MGS reports its current decoded-page, packed-metadata, and packed full-response charges separately as described below.

Applications can switch these Gaussian budgets coherently through one entry point:

```rust
engine.apply_gaussian_runtime_preset(GaussianRuntimePreset::Performance);
```

`Performance`, `Balanced`, and `Quality` are platform-aware starting points.
They reset only Gaussian quality and resource budgets, cover both MGS and
Streamed SOG when enabled, and leave unrelated renderer settings unchanged.
The packed-MGS complete-response safety choice is preserved. Applications can
still override the low-level settings above after applying a preset.

`Performance` and `Balanced` use
`GaussianBudgetStrategy::PreserveReferenceDensity`: source-level visibility
leaves rejected Regions' reference shares unused, so a spatially partitioned
MGS is compared with a static source at equivalent sampling density. `Quality`
uses `FillVisible`, redistributing that capacity over surviving Regions for a
deliberate detail-for-cost trade. For format benchmarks, hold the camera,
preset, strategy, viewport, and workset limit constant; comparing different
strategies measures different rendered sample densities, not codec overhead.

`GaussianWorksetStats` exposes the complete funnel through
`reference_splats()`, `candidate_splats()`, `preserve_selected_splats()`,
`refilled_splats()`, and `selected_splats()`. A useful MGS asset should reduce
the candidate stage in partial views; a nonzero refill count explains when a
quality preset intentionally spends the recovered capacity again.

## 5. Streamed SOG and Myth Gaussian Stream

For new publish pipelines, MGS is Myth's format-independent native streaming
contract. Its camera planner consumes Regions and Representations without
depending on SOG file organization; Loose and Packed MGS share identical
logical manifests and Page decoding. The standard renderer automatically
submits non-blocking, coalesced demands, retains the previous ready selection
during transition, and applies the same per-view workset budget used by static
and Streamed SOG assets.

Schema 0.10 requires finite-support bounds for every Representation. Combined
with spatially coherent Pages, this lets a close camera reject unrelated
Representations before preprocess and sort. MGS therefore earns its additional
metadata through selective work, LOD, range-addressable transport, and bounded
residency; wrapping source-order Pages in a manifest alone provides none of
that performance value.

Schema 0.10 registers two context-specific MGS-native lossless encodings.
`codebook-q16-page-rans-v1` (`CodebookQ16PageRansV1`) is restricted to one
Codebook-Q16 Page geometry Resource. `codebook-q16-table-rans-v1`
(`CodebookQ16TableRansV1`) is restricted to the coefficient Resource owned by
a `myth-codebook-q16-v1` SharedTable. Loose and Packed loaders verify stored
length and digest, then dispatch only from the validated owner context: Page
rANS is bound to `splatCount`/`shDegree`, and table rANS to
`entryCount`/`shDegree`. Generic use and cross-context use are rejected. Each
decoder reconstructs exact canonical bytes before the existing Codebook
parser, so the GPU layout and steady-state render path remain unchanged.

Page-rANS v1 uses only the promoted `MGSNPA13` version-13 wire: a fixed
74-byte header binds the Page context and precedes 17 streams at degree zero
or 19 otherwise. Its reversible transforms, byte predictors, raw/rANS14 modes,
and optional four-context rANS streams remain inside one independently fetched
Page Resource. The decoder rejects every earlier laboratory envelope and any
header, stream dependency, model, payload, or canonical reconstruction that
does not close exactly under the manifest-bound context.

Table-rANS v1 uses header byte 10 as a whole-table transform selector: `0`
means the reversible wrapping-byte RGB chain `[R, G-R, B-G]`, while `1` means
absolute `[R, G, B]` planes; byte 11 is reserved and must be zero. The writer
builds both complete framed stream catalogs, independently selects predictor
and raw/rANS14 storage per plane inside each, then records the shorter complete
catalog. RGB-chain wins an exact whole-table tie. The decoder rejects every
other transform value and does not retain a separate legacy path.

MGS is still pre-release and current-schema-only. The runtime accepts only
Schema 0.10; Schema 0.9 and every earlier asset are rejected and have no
migration or compatibility path. Recook them with the current toolchain.
Native Page and SharedTable rANS are context-specific production choices, not
permanent compression defaults for every Resource. Future encodings must
preserve Page/Range granularity and pass the same Native/WASM size, decode-time,
and peak-memory gates.

### Source-equivalence image gate

Spatial reordering must pass an image gate against the source asset before it
is published. A native `rdg_bench_support` build accepts a
`myth.gaussian-quality-fixture.v1` manifest through
`MYTH_GAUSSIAN_QUALITY_PROBE` and writes linear, premultiplied HDR RGBA16F plus
an EXR and JSON sidecar to `MYTH_GAUSSIAN_QUALITY_OUTPUT`. For a source/MGS
comparison, use the same full-scene camera and compositing contract, set
`frame.max_active_splats` high enough for the complete finest representation,
and require `frame.require_full_workset: true`. The MGS fixture declares the
expected exact level with `asset.mgs_representation_level: 0`. The probe holds
RAII CPU leases for that closure and rejects the capture unless submitted
renderer presentation telemetry confirms every Region drew and settled on the
same Representation level; CPU readiness alone never passes the gate.

Every fixture declares an explicit `gate`: source capture uses
`{"mode":"capture"}`; MGS comparison uses `{"mode":"compare", ...}` with a
fixture-relative `.rgba16f` path, its required SHA-256, and maximum absolute and
root-mean-square error limits. Unknown or missing fields, a reference that
escapes the fixture directory, a digest mismatch, a partial workset, non-finite
data, a dimension mismatch, or an exceeded threshold all fail the run. The
sidecar records the verified reference digest and measured errors. Zero
thresholds require byte-identical RGBA16F output. This gate tests source
equivalence; the close-camera performance matrix is a separate test and must
keep preset, budget strategy, workset, viewport, and camera fixed.

### Packed MGS over HTTP

Packed `.mgs` is designed for servers that honor HTTP Range requests. The
default `MgsResourcePolicy` uses
`AssetFullResponsePolicy::Reject`: if a server ignores an exact Range request
and returns `200 OK` with the complete object, loading fails instead of silently
downloading the whole asset. This is the production contract and preserves
bounded, out-of-core transport.

For a development server that cannot provide Range responses, an application
may explicitly allow one complete response with a physical byte limit. Set the
policy before opening the `.mgs` source:

```rust
use std::num::NonZeroU64;
use myth::AssetFullResponsePolicy;

let mut resources = engine.assets.gaussian_streaming_resource_policy();
resources.mgs = resources
    .mgs
    .with_packed_full_response_policy(AssetFullResponsePolicy::AcceptBounded {
        max_bytes: NonZeroU64::new(128 * 1024 * 1024).unwrap(),
    });
engine
    .assets
    .set_gaussian_streaming_resource_policy(resources)
    .expect("valid Gaussian streaming resource policy");
```

`AcceptBounded` is an explicit development fallback, not a substitute for
correct production hosting: it downloads and retains the complete object and
therefore gives up the network-memory benefit of Range streaming. Responses
larger than `max_bytes` are rejected.

The MGS sub-policy `cpu_cache_budget_bytes` is one budget across MGS sources,
shared by decoded page/table data, required packed metadata, and any accepted
complete-response cache. It is independent of the Streamed SOG cache.
`MythGaussianStreamStats` exposes these charges as
`decoded_cache_bytes`, `packed_metadata_bytes`, and
`full_response_cache_bytes`; `cache_bytes` is their sum. The same snapshot also
reports `full_response_fallbacks` and `full_response_evictions`:

```rust
let stats = engine
    .assets
    .myth_gaussian_stream_snapshot(handle)
    .map(|snapshot| snapshot.stats());
```

MGS source policies, spatial/LOD authoring, cache behavior, validation, and
deployment are maintained with the standalone
[Myth Gaussian Toolchain](https://panxinmiao.github.io/myth-gaussian-toolchain/advanced/gaussian-streaming-format).
At runtime, every MGS uses the same Region/Representation/Page selection model
whether it stores one level or several.

SOG v2 semantics come from PlayCanvas's
[SOG v2 specification](https://developer.playcanvas.com/user-manual/gaussian-splatting/formats/sog/).
MGS is an independent Myth container, not a PlayCanvas SOG wire format and not
endorsed by PlayCanvas. SplatTransform uses the
[MIT license](https://raw.githubusercontent.com/playcanvas/splat-transform/main/LICENSE);
the license and attribution requirements of each converted asset remain
separate and must travel with the deployment.

`lod-meta.json` is a true out-of-core entry point, not a request to recursively download every static SOG resource. Myth supports the formal v1 manifest and the current SuperSplat prerelease manifest.

Runtime behaviour:

1. Load the environment and coarsest representation of every leaf, making the top-level handle renderable.
2. Select leaf LODs using the frustum, distance, FOV, and scene budget.
3. Fetch complete SOG chunks within concurrency and CPU-cache budgets.
4. Continue drawing the old level for the same leaf until every GPU page for the new LOD is resident.
5. Cancel and clean up the associated streaming state when the top-level handle is removed or replaced.

Manifest `offset/count` values are splat-index ranges in the decoded chunk, not HTTP byte ranges. Multiple leaf/LOD ranges can share the same physical chunk, pages, and appearance tables.

Static PLY, NPZ, SPZ, and SOG data remains fully resident on the CPU. Streamed
SOG and MGS have out-of-core lifecycles; MGS additionally supports one packed
range-addressable object and per-resource integrity.

Every Gaussian scene instance supports independent presentation state, so separate nodes that share one asset can each set a `GaussianPresentation`. The built-in `GaussianRadialReveal` takes an application-provided `progress`; the renderer does not own a playback clock, and the default `GaussianReveal::None` has no presentation effect. Streamed SOG and MGS share the same LOD constraints. The default `Progressive` mode starts newly visible content at the coarsest authored tier and refines one tier per atomic transition. `Adaptive` skips the staged refinement and targets the current camera-optimal tier directly; `CoarsestOnly` is a hard pin:

```rust
let mut reveal = GaussianRadialReveal::new(center, end_radius)?;
reveal.set_progress(progress)?;
let instance = GaussianInstance::with_lod_constraint(
    streamed_cloud,
    GaussianPresentation::new(GaussianReveal::Radial(reveal)),
    GaussianLodConstraint::CoarsestOnly,
);
let node = scene.add_gaussian_instance("streamed_gaussian", instance);

scene.set_gaussian_lod_constraint(node, GaussianLodConstraint::Progressive);
```

Streamed SOG keeps instance/leaf transition state. MGS keeps logical active and
target state per scene, camera, node, and Region. Nodes sharing one handle may
therefore use conflicting constraints without overriding one another, while
common physical Pages remain decoded, uploaded, and resident only once.

MGS transport/decode readiness and presentation readiness are intentionally
separate. `MythGaussianStreamSnapshot` reports cache and aggregate RAII-demand
work; it does not claim that CPU-ready data was drawn. Use
`Renderer::gaussian_streaming_presentation_stats()` for submission-transactional
Region state, including the active/desired/intermediate Representation,
transition CPU/GPU readiness, first submitted draw, and the normalized
`LoadingInitial`, `UploadingInitial`, `Recovering`, `Refining`, `SingleLevel`,
`PinnedCoarsest`, or `Settled` phase. A first submitted draw is a queue
submission boundary, not proof of GPU completion or visible pixels. If an
active closure is evicted, `Recovering` may report a complete resident fallback
through `active()` while `transition_target()` names the closure being restored;
partial closures are never exposed as active.

`gaussian_lod_streaming` is the high-quality coarse-to-fine / radial-reveal showcase for Streamed SOG. On Native, it can start without an asset and then open either a Streamed SOG directory or `lod-meta.json` from the UI:

```powershell
cargo run --release --example gaussian_lod_streaming --features 3dgs-sog
```

A command-line directory/`lod-meta.json` and `MYTH_GAUSSIAN_ASSET` remain available for automatic launch. The showcase keeps the current view until a replacement source completes its coarse bootstrap; cancelling the picker or failing a load does not clear the displayed asset.

The initial camera does not perform a traditional mesh-style fit against the complete AABB. The showcase weights Streamed SOG leaves by their finest-available splat counts, uses the weighted median as its target, frames the central 25%–75% range for a closer opening view, and retains the central 10%–90% range as the main Reveal scale. Reveal then uses a short tail to cover the complete bounds so distant content cannot pop in when the default presentation returns; those bounds also set the far plane and Orbit limit. This is only a showcase fallback when no authored view is available and does not change the general `Camera` behavior.

For WASM, build the single Gallery example and serve `dist/gallery` over HTTP:

```powershell
cargo xtask build-gallery --release --only gaussian_lod_streaming
```

You can open `viewer.html?example=gaussian_lod_streaming` and enter the hosted `lod-meta.json` URL in the UI; `#content=<URL-encoded lod-meta.json URL>` remains available for automatic loading. A browser single-file picker cannot provide the sibling chunks referenced by the manifest, so a local Streamed SOG directory must first be hosted over HTTP. Press `R` to replay and `Space` to pause or resume. Use the mouse to Orbit/zoom the view; automatic Orbit can continue while the view is idle.

## 6. Voxel and First Person

`WalkControls`, `FirstPersonConstraint`, and the generic `CharacterCollisionQuery` are engine capabilities with no 3DGS feature dependency; Free Flight needs neither Gaussian nor voxel support. `3dgs-voxel` adds the official voxel 1.1 JSON/BIN pair and a `.voxel.zip` containing exactly one same-stem pair. A voxel companion is an independent collision asset and is never loaded implicitly from the Gaussian filename.

Voxel 1.1 data is expressed in the PlayCanvas render frame. Apply the coordinate adapter when connecting it to a Gaussian node:

```rust
let voxel_handle = engine
    .assets
    .load_voxel_collision_async("assets/3dgs/scene.voxel.json")
    .await?;
let voxel_asset = engine
    .assets
    .voxel_collisions
    .get(voxel_handle)
    .expect("the voxel handle has finished loading asynchronously");

let voxel_to_world = gaussian_node_to_world
    * playcanvas_voxel_to_gaussian_render_local_transform();
let world_query = TransformedCollision::new(voxel_asset.as_ref(), voxel_to_world)?;

let eye = Vec3::new(0.0, 1.6, 0.0);
let mut walk = WalkControls::new(eye, eye + Vec3::NEG_Z);
walk.spawn_near_voxel(&world_query, eye, VoxelWalkSpawnPolicy::default())?;

// look_enabled should be true only after the window backend confirms cursor capture.
walk.update(camera_transform, &engine.input, &world_query, look_enabled, dt)?;
```

`TransformedCollision` currently requires uniform scale, no shear, and local Y parallel to world Y. Character size, eye height, step, skin, and speed are application settings rather than properties of the voxel file format.

`Camera::screen_ray` produces a platform-independent world ray; `WalkTargetNavigator` converts a click destination into the same `WalkCommand` used by the keyboard. Point-and-Go uses straight-line steering without a navmesh or pathfinding; when an obstacle blocks the destination it finishes as `Blocked`, but remains in First Person collision mode.

First Person is one unified navigation mode. Without a voxel companion it remains available as Free Flight; attaching a voxel adds collision and Point-and-Go. `N` toggles between collision and No-clip. When returning from No-clip, the controller tries to enable collision safely at the current position and stays in Free Flight if the character capsule still overlaps solid space.

Applications can construct a query-free Free Flight controller directly:

```rust
let mut first_person = WalkControls::new_free_flight(eye, eye + Vec3::NEG_Z);
first_person.update_free_flight(camera_transform, &engine.input, look_enabled, dt)?;
```

## 7. Viewer and Interaction

The unified example can load a Gaussian asset and an optional voxel companion:

```powershell
cargo run --release --example gaussian_splatting_viewer --features 3dgs-full
```

Open or drop a Gaussian first, then optionally choose a `.voxel.json` or `.voxel.zip` through the separate control. A JSON entry requires the sibling `.voxel.bin` at the same path. Switching the Gaussian clears collision data that belonged to the old view. If First Person is active, it degrades to Free Flight instead of exiting navigation.

For Gaussian Packages, the Native Viewer supports selection and drag-and-drop
of `.myth-gaussian.json`. The Web Viewer accepts
`#content=<percent-encoded Package URL>`, including signed URLs and Loose
Package siblings served from the same logical directory. It applies
`content.resourceToPackage`, `defaultView`, and collision companion transforms.
When a loaded Package carries build provenance, **Export Current Camera for
Authoring...** writes a strict `.myth-gaussian-view.json` handoff. The Viewer
never opens or rewrites a Build Recipe; apply the handoff with the
[Myth Gaussian Toolchain](https://panxinmiao.github.io/myth-gaussian-toolchain/advanced/gaussian-packages).

The Viewer exposes these First Person interactions:

- `Tab` enters First Person from the current Orbit position, or returns to Orbit. It uses Free Flight when no voxel is available or a safe collision spawn cannot be established.
- With collision available, `Choose Walk spawn on surface` selects a safe spawn on an occupied surface. Left-click or single-finger tap sets a Point-and-Go destination; `WASD` moves manually and cancels the automatic target, and `Space` jumps.
- `N` switches from collision to No-clip; press it again to try restoring collision safely at the current position. If the capsule overlaps solid space, First Person remains in Free Flight.
- In Free Flight, hold right-click for Direct movement with `WASD`; `Space`/`Q` moves up/down.
- Holding right-click enters Direct and captures the pointer. On release, collision mode returns to Point-and-Go; Free Flight stops manual navigation and restores visual selection.
- `R` returns to the spawn for the current First Person session and restores its saved constraint. If that session entered No-clip from collision, it returns to the safe collision spawn and restores collision. A pure Free Flight session returns to its Free Flight spawn.
- `Escape` remains a safety release for Direct pointer capture.

### Scene ray queries

`Scene::raycast` provides a scene-authoritative query for CPU-readable static triangle meshes:

```rust
let outcome = scene.raycast(
    world_ray,
    &engine.assets,
    SceneRaycastOptions::default(),
);
if let Some(hit) = outcome.hit {
    println!("hit {:?} at {:?}", hit.node, hit.world_position);
}
```

The query uses Scene's cached world transforms; call `scene.update_matrix_world()` after transform edits. The result also reports `limitations`. Skinned, morphed, non-triangle, or CPU-unavailable geometry is not silently treated as an exact miss; set `allow_bounds` explicitly when a bounds fallback is acceptable. This CPU query does not cover Gaussians—use asynchronous visual picking below for rendered Gaussian surfaces.

### Asynchronous visual picking

With `3dgs` enabled, applications can queue a non-blocking pick against a subsequent submitted view. Requests are FIFO, and each eligible view advances at most one request:

```rust
let request = engine.request_visual_pick(
    myth::math::UVec2::new(pixel_x, pixel_y),
    VisualPickOptions::default(),
)?;

match engine.try_resolve_visual_pick(request)? {
    VisualPickStatus::Pending => {}
    VisualPickStatus::Ready(result) => {
        if let Some(hit) = result.hit {
            println!("hit {:?} at {:?}", hit.node, hit.world_position);
        }
    }
    _ => {}
}
```

Coordinates are physical render-target pixels with a top-left origin. Web UIs must convert CSS coordinates using the canvas's actual backing size. A result describes a visible point in the submitted frame; it does not make that point navigable. Collision and Point-and-Go continue to use voxel data, while Free Flight performs no surface navigation. Current coverage contains `VisualPickCoverage::GAUSSIAN` but not opaque meshes. The default alpha threshold is `0.3`, so `hit: None` excludes neither an opaque mesh nor a visible Gaussian below that threshold at the same pixel. Poll every request to completion or call `cancel_visual_pick` when abandoning it.

## 8. Relighting

Relighting uses an ordinary glTF/GLB proxy aligned with the Gaussian scene to transfer Myth's standard lights, IBL, and shadows onto the Gaussian image. The proxy is not part of SOG/SSOG and is hidden from the main colour pass. Place it under the same world transform as the Gaussian node and give it valid normals and an opaque `PhysicalMaterial`. A linear 0.5-gray material with metalness 0 and roughness 1 is neutral with the default `brightness = 2`.

```rust
let proxy = scene.instantiate(proxy_prefab.as_ref());
scene.set_gaussian_relighting_proxy_subtree(
    proxy,
    Some(GaussianRelightingProxy::new()),
);

scene.edit_gaussian_relighting_settings(|settings| {
    settings.set_enabled(true);
    settings.set_blend(1.0).unwrap();
    settings.set_brightness(2.0).unwrap();
    settings.set_background(1.0).unwrap();
    settings.set_texture_scale(0.5).unwrap();
});
```

`blend` controls effect strength, `brightness` scales proxy lighting, `background` is the multiplier outside proxy coverage, and `texture_scale` controls the offscreen target budget from `0.1..=1.0`. If the proxy is missing, still loading, or contains no eligible opaque Physical mesh, the Gaussian image remains unchanged. `enabled = false` or `blend = 0` creates neither a relighting pass nor its textures. The same path works for static PLY/NPZ/SPZ/SOG and Streamed SOG because modulation happens in the unified Gaussian composite.

Run `cargo run --release --example gaussian_relighting --features 3dgs-sog,gltf` for the built-in matched Gaussian/proxy showcase. The Native build can also accept a SOG (or `lod-meta.json`) plus a glTF/GLB proxy with Draco already decoded.

## 9. Web Assets and Deployment

The Web Viewer can identify both visual and collision assets in the URL fragment:

```text
#content=<Gaussian or lod-meta.json URL>&voxel=<voxel URL>&spz-frame=splat-transform-raw-rdf
```

Encode parameter values normally as URLs. A fragment is not included in the hosting server's request target or Referer, so it is the preferred way to carry signed asset URLs. The legacy query entry point is suitable only for public assets that contain no query or fragment of their own.

`spz-frame` applies only to SPZ files without a concrete coordinate tag. Its values are `official-rub` (the default) and `splat-transform-raw-rdf`; the Viewer never guesses from payload values.

A browser-picked Loose Package JSON cannot grant access to sibling files.
Serve the directory over HTTP and launch the Package by URL instead. The
page-query form is accepted only when the asset URL has no query or fragment;
use fragment launch for signed URLs.

Deployment constraints:

- Asset URLs must use HTTP(S) and cannot carry a username or password in URL userinfo.
- An HTTPS page refuses to load an HTTP asset.
- Browsers cannot inspect redirect targets before following them, so Myth's HTTPS Fetch rejects every redirect. Provide the direct final HTTPS URL.
- Every HTTP request has a 30-second deadline. Published pages should send `Referrer-Policy: no-referrer`.
- Myth-owned logs remove URL userinfo, query, and fragment data. Do not globally enable `ureq=trace` while using signed URLs: the third-party transport may log the complete URL before Myth can redact it.
- `AssetReadCancellation` is a cancellation token scoped to one read, not cancellation of an `AssetServer` handle that may be shared by several callers.
- The current WASM HTTP backend targets the browser main thread; Node.js and WebWorker are not currently supported targets.

## 10. Current Limitations

- Static Gaussian assets are not out-of-core; large static assets still occupy their complete CPU source memory.
- `ReferenceEncoded` preserves encoded-domain blending within the Gaussian layer. The layer is resolved to linear premultiplied HDR before Bloom and Tone Mapping; it is not an exact final display-referred gamma blend against every possible HDR background.
- The highest SH band of SPZ degree-4 assets is not rendered yet.
- Point-and-Go does not perform pathfinding.
- Relighting is currently scoped to one Scene/main view; multi-camera, XR, and automatic proxy pairing are not included yet. Visual picking currently covers Gaussian fragments but does not return opaque mesh hits.
- The relighting proxy is a separate CPU-direct supplemental draw domain. Production configurations should use `GpuDrivenMode::Auto` or `Off`; combining `Required` with a hidden shadow-casting proxy reports an unsupported shadow domain explicitly.

## Related Documentation

- Author and validate MGS and Gaussian Packages → [Myth Gaussian](https://panxinmiao.github.io/myth-gaussian-toolchain/)
- Understand asset, residency, and streaming boundaries → [Gaussian Runtime Architecture](/architecture/gaussian-runtime)
- Understand where 3DGS enters the frame → [Render Paths & Frame Composer](/architecture/rendering-pipeline)
- Try the 3DGS demo online → [Gallery](https://panxinmiao.github.io/myth)
