# Loading and Gaussian Streaming

Myth separates the lifetime of an asset source from the per-view work selected for rendering. Resident formats keep their complete CPU source after loading; MGS and Streamed SOG maintain out-of-core state and fetch finer content as the camera demands it.

For new streaming deployments, prefer MGS. Streamed SOG remains a compatibility source for existing `lod-meta.json` scenes, not a requirement imposed on the rest of the runtime.

## Load resident sources

The synchronous `AssetServer` entry points return a handle immediately. Asset storage is populated when background loading completes:

```rust
let ply = engine
    .assets
    .load_gaussian_ply("assets/3dgs/object.ply");
let npz = engine
    .assets
    .load_gaussian_npz("assets/3dgs/object.npz");
let spz = engine
    .assets
    .load_gaussian_spz("assets/3dgs/object.spz");
let sog = engine
    .assets
    .load_gaussian_sog("assets/3dgs/object.sog");

let node = scene.add_gaussian_asset("object", spz);
```

Use an asynchronous entry point when later setup depends on a usable asset:

```rust
let cloud = engine
    .assets
    .load_gaussian_sog_async("assets/3dgs/object.sog")
    .await?;
```

An unpacked SOG `meta.json` requires `AssetServer`, because its image streams are resolved relative to the manifest. When self-contained SOG bytes already exist in memory, the low-level decoder is available:

```rust
use std::io::Cursor;

let asset = myth::load_gaussian_sog(Cursor::new(sog_bytes))?;
let handle = engine.assets.gaussian_assets.add(asset);
```

Expanded `GaussianCloud` data is a CPU reference/export representation, not a renderable page layout. Existing covariance data can be adapted explicitly with `GaussianCloud::try_pack_myth_packed_v1()`; new programmatic producers should prefer `GaussianPackedV1Builder`.

### Untagged SPZ coordinate frames

An SPZ file without a concrete coordinate-system tag defaults to the official RUB convention. If the source is known to come from a SplatTransform workflow that omitted the tag while retaining raw RDF values, select that policy explicitly:

```rust
let options = myth::SpzLoadOptions {
    untagged_source_frame: myth::SpzUntaggedSourceFrame::SplatTransformRawRdf,
};
let cloud = engine
    .assets
    .load_gaussian_spz_with_options("assets/3dgs/raw-rdf.spz", options);
```

This option is not content-based auto-detection. Valid coordinate metadata in the file always takes precedence, and contradictory or malformed metadata fails loading. Source-policy decisions for a production pipeline belong in the [MGS authoring guide](https://panxinmiao.github.io/myth-gaussian-toolchain/guide/author-mgs).

### SPZ v4 and SH4

The generic SPZ runtime preserves and renders all 25 SH coefficients declared by an SPZ v4 degree-4 asset. MGS 0.13 deliberately follows the KHR Gaussian-splatting core and accepts only SH0–3, so cooking an SH4 SPZ to MGS fails at the semantic boundary instead of silently truncating it. PLY, NPZ, SOG, and direct SPZ loading retain their own source-format limits outside the MGS wire contract.

## Load MGS and Gaussian Packages

MGS and Package entry points are asynchronous because a validated renderable bootstrap and companion bindings must settle before the result is exposed:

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

Store `GaussianPackageAsset` in application state while the scene uses any
visual or collision binding from it. The node stores a handle. The package
value and its clones own anonymous visual and voxel resources and keep the MCS
source generation active. When swapping packages, wait for the replacement to
load, detach the old bindings, and finish their pending consumers before
releasing the last old package clone.

Package loading performs a bounded manifest read and resolves only catalog-declared resources. Loose resources are checked against their declared length and digest. Packed MGS authenticates its index before fetching individually verified ranges, so the first render does not require a complete-container download.

The runtime requires MGS schema `0.13` for both transports. That schema is
the MGS 1.0 Freeze Candidate wire contract and remains pre-release. New
Gaussian Packages use schema `0.17` and can bind a Packed MCS `0.1` companion
to an MGS visual. The [Package guide](/advanced/3dgs-integration#portable-package-scene-guides)
describes the legacy `0.15` reader and its limits.

For older MGS assets, recook from the original source and rebuild any Package
that references the output so its resource lengths and digests match. Pin the
matching Engine and Toolchain revisions and record the source digest and cook
options for reproducibility. Run `myth-3dgs mgs validate <asset> --decode` on the
new output before loading it in the Engine. See the
[Toolchain's authoring guide](https://panxinmiao.github.io/myth-gaussian-toolchain/guide/author-mgs)
for the full workflow.

## Understand the three source lifecycles

### Resident assets

PLY, NPZ, SPZ, and static SOG retain their complete compact CPU source after loading. Their GPU pages can still upload and evict incrementally, but the source is not network- or spatially streamed.

### Streamed SOG compatibility

`lod-meta.json` is a true out-of-core entry point. Myth supports the formal v1 manifest and the current SuperSplat prerelease manifest.

The compatibility runtime:

1. Loads the environment and the coarsest renderable data needed for bootstrap.
2. Selects leaf LODs from the frustum, distance, FOV, and scene budget.
3. Fetches complete SOG chunks within concurrency and CPU-cache budgets.
4. Keeps drawing the old level until every GPU page for the replacement is resident.
5. Cancels and releases source state when the top-level handle is removed or replaced.

Manifest `offset/count` values identify splat ranges in a decoded chunk, not HTTP byte ranges. This distinction matters when diagnosing network traffic.

### Native MGS

MGS is Myth's format-independent out-of-core runtime contract. The camera planner selects a graph of Regions and Representations without depending on source-file organization. Loose and Packed MGS have the same logical behavior: loose resources are separate immutable objects, while a packed `.mgs` binds them to authenticated byte ranges.

The renderer issues non-blocking, coalesced demands and keeps a complete previous selection visible during refinement. A target becomes active only when its complete CPU closure is decoded, all required GPU pages are resident, and the transition is published by a successfully submitted frame. Missing pages never produce a partially updated Region.

MGS value comes from selective work as well as transport: spatially coherent Regions can be rejected before preprocess and sorting, while authored Representations can trade detail for screen-space cost. A single-level MGS still benefits from paging, spatial selection, range transport, and bounded residency; multi-level LOD is optional authoring policy.

Container structure, resource encodings, validation, and authoring policy are documented by [Myth Gaussian](https://panxinmiao.github.io/myth-gaussian-toolchain/concepts/mgs-model) rather than repeated here.

## Control presentation and LOD transitions

Every Gaussian scene instance owns its presentation and LOD constraint. Two nodes can share one physical asset while selecting different logical levels; common pages are still decoded, uploaded, and resident only once.

- `Progressive` is the default for a stream. If the complete camera-desired closure is already decoded on the CPU and resident on the GPU, it can become active directly. Otherwise a cold start uses the coarsest authored tier whose projected error does not exceed `progressive_bootstrap_max_error_pixels`, rather than unconditionally starting at the coarsest tier, and then refines one stored tier per atomic transition toward the desired tier.
- `Adaptive` targets the camera-optimal tier directly.
- `CoarsestOnly` pins the independently selected stream to its coarsest authored tier.

For authored-error Regions, `projected_error_hysteresis_ratio` adds a symmetric dead band around `target_error_pixels` (10% by default). The renderer remembers the pre-budget camera+hysteresis tier independently for every view, instance, and Region: it refines only above the upper threshold and coarsens only below the lower threshold. Scene-budget enforcement then produces the authoritative desired tier for quota, transition, and demand. A tighter budget can therefore force immediate coarsening, while transient pressure from static content, always-resident Regions, or other instances never seeds history and disappears on the next plan after that pressure is removed. Changing the instance LOD constraint, LOD selection policy, or configured scene splat budget invalidates the old history for one stateless plan; active and target leases remain available for the normal atomic transition. Distance-fallback Regions retain their stateless distance-band selection.

```rust
let mut reveal = GaussianRadialReveal::new(center, end_radius)?;
reveal.set_progress(progress)?;
// The compatibility setter keeps both widths equal. Advanced applications
// can style the visible wave without changing covariance-restoration timing.
reveal.set_band_width(1.0)?;
reveal.set_visual_band_width(1.5)?;
reveal.set_shape_band_width(0.5)?;

let instance = GaussianInstance::with_lod_constraint(
    cloud,
    GaussianPresentation::new(GaussianReveal::Radial(reveal)),
    GaussianLodConstraint::CoarsestOnly,
);
let node = scene.add_gaussian_instance("streamed_city", instance);

scene.set_gaussian_lod_constraint(node, GaussianLodConstraint::Progressive);
```

Transport readiness and presentation readiness are deliberately different. `AssetServer::myth_gaussian_stream_snapshot()` describes immutable source/cache state and aggregate demand work. `Renderer::gaussian_streaming_presentation_stats()` describes what a submitted frame actually selected, including active, desired, and intermediate Representations, CPU/GPU readiness, first submitted draw, and the normalized transition phase.

`GaussianRadialReveal` has independent visual and shape bands. The visual band controls the opacity, lift, tint, and dot fronts; the shape band controls covariance restoration. The original `set_band_width()` API remains compatible and sets both widths atomically. This lets an application keep a screen-visible highlight while bounding each splat's dot-to-source morph time.

For delayed-dual-wave MGS presentation, `Renderer::gaussian_radial_view_coverage_stats()` returns a low-cardinality snapshot for the last successfully submitted view. Each instance aggregate is fenced by source, presentation, camera, submitted frame, physical viewport, and projection kind, and reports projected physical-pixel area, visible radial span, radial pixels per source unit, contributing Region count, and confidence. The estimate uses submitted non-empty draw evidence plus authored active-Representation bounds, accounts for perspective or orthographic projection, near-plane clipping, and non-uniform instance transforms, and requires neither a GPU readback nor public per-Region materialization. A consumer should retain a scene-relative fallback when confidence or spatial coverage is insufficient.

A first submitted draw is a queue-submission boundary, not proof of GPU completion or visible pixels. This distinction lets applications present honest loading and refinement UI without blocking the renderer.

Brief frustum exits use a bounded `visibility_grace_frames` interval. During that interval the renderer retains the Region's active and target leases so a quick camera reversal need not restart cold bootstrap, but the Region stops drawing immediately and does not touch or refresh GPU residency. Explicitly hidden or removed instances still release their view state immediately; the grace applies only to temporary camera visibility changes.

## Configure budgets and inspect pressure

Default runtime budgets are starting points rather than asset limits:

| Target | Active splats per view | GPU source soft budget | Upload per submitted frame | Streamed SOG CPU cache | MGS CPU cache |
| --- | ---: | ---: | ---: | ---: | ---: |
| Native | 4,000,000 | 512 MiB | 64 MiB | 512 MiB | 512 MiB |
| WASM | 2,000,000 | 192 MiB | 16 MiB | 128 MiB | 256 MiB |

The GPU and CPU-cache values are soft budgets. A visible workset or required bootstrap may temporarily exceed one to preserve forward progress; device storage-buffer and compute limits still cap the final per-view workset.

Visible active MGS Representations retain their **complete physical-page closure**
on every submitted frame, including pages receiving zero selected splats after
quota rounding. Drawing quota is not a residency lease. Otherwise budget/TTL
maintenance can evict a zero-quota page, invalidate the whole atomic Region,
then repeatedly recover it and redistribute `FillVisible` quotas at a stationary
camera. This lease applies only to current visible main/shadow dispatches, not
every loaded LOD or offscreen Region. Leaving visibility releases the lease;
normal budget/TTL reclamation resumes. Zero-quota pages of non-atomic sources
retain their previous skip behavior. The fix does not increase the splat cap.

Under `PreserveReferenceDensity`, the workset first assigns each Region a quota in its desired post-LOD population domain, then maps that quota onto the currently active Representation with stable nested page-local sampling. An active transition in one Region therefore does not move the reference intervals or reshuffle the selected source indices of other Regions. Increasing or decreasing a workset cap grows or shrinks nested samples; a lower budget should produce a lower but temporally stable density instead of full-sample shimmer.

The Native and WASM defaults intentionally remain different. WASM's lower workset, residency, upload, and cache budgets can reduce visible density or delay refinement relative to Native, but both targets use the same stable-selection contract; the lower browser budget should not itself cause stronger temporal reshuffling.

MGS transport and decode work has a separate hard admission gate shared by all
active MGS sources:

| Target | Resource reads | Decode stages | In-flight stored bytes | In-flight decoded bytes |
| --- | ---: | ---: | ---: | ---: |
| Native | `clamp(CPU × 2, 4, 16)` | `clamp(CPU − 1, 1, 8)` | 128 MiB | 256 MiB |
| WASM | 4 | 1 | 32 MiB | 64 MiB |

These limits bound background work rather than cache residency. A Page whose
declared Resource closure cannot fit an explicit byte limit fails with a policy
diagnostic; the runtime does not temporarily oversubscribe a hard limit. This
keeps several simultaneously loaded scenes from multiplying request, decode,
or temporary-memory pressure.

Use a preset for a coherent baseline:

```rust
engine.apply_gaussian_runtime_preset(GaussianRuntimePreset::Balanced);
```

Then override only what the application needs:

- `RendererSettings::gaussian_workset`: per-view splat limit.
- `RendererSettings::gaussian_residency`: persistent GPU-source and per-frame upload budgets.
- `RendererSettings::gaussian_lod`: target screen-space error, fallback distance bands, behind-camera penalty, scene splat budget, progressive-bootstrap error ceiling, and visibility grace.
- `AssetServer::set_gaussian_streaming_resource_policy()`: MGS and, when enabled, Streamed SOG cache/transport policy.

Useful read-only snapshots include:

- `Renderer::gaussian_workset_stats()` for reference, candidate, selected, and dropped splats.
- `Renderer::gaussian_residency_stats()` for source residency, uploads, deferrals, and evictions.
- `AssetServer::myth_gaussian_stream_snapshot(handle)` for MGS cache and demand state.
- `AssetServer::myth_gaussian_stream_admission_snapshot()` for lock-free
  cross-source request, decode, and in-flight-byte pressure.
- `AssetServer::streamed_sog_snapshot(handle)` for Streamed SOG fetch/decode/cache state.
- `Renderer::gaussian_streaming_presentation_stats()` for submitted transition state.
- `Renderer::gaussian_radial_view_coverage_stats()` for submitted delayed-dual-wave screen coverage without a GPU readback.

MGS and Streamed SOG have independent CPU caches and eviction semantics. Their budget values are not shares of one physical cache.

## Serve Packed MGS with HTTP Range

Packed `.mgs` expects a server that honors exact HTTP Range requests. The default `MgsResourcePolicy` rejects a `200 OK` complete-object response to a range request instead of silently downloading the whole asset. This preserves bounded out-of-core behavior.

Check the final CDN URL with a small range such as `Range: bytes=0-63`.
Expect `206 Partial Content`, `Content-Range: bytes 0-63/<object length>`,
`Content-Length: 64`, and identity bytes. Disable compression or other
content transformations on the Packed route. For cross-origin Web loads,
allow the Viewer origin and expose `Content-Range` and `Content-Encoding`
to Fetch. Verify those headers in the browser as well as at the origin.

| Symptom | What to check |
| --- | --- |
| `200 OK` for a Range request | Verify that the intermediary forwards Range and serves the original Packed object. |
| `206` fails validation | Check the exact returned span, length and encoding. A header hidden by CORS can look like a missing header. |
| `416` or an integrity error | Confirm the index and returned bytes come from the same immutable asset revision. |
| Temporary `503`, `429` or a transport interruption | Inspect the retry count in the source snapshot. The runtime retries transient Range failures with a bounded backoff. |

Packed MCS reports collision transport failures directly to the caller.
If a bootstrap read fails, keep the current Package active and retry the
replacement load once the source is available again.

For a development server that cannot return ranges, an application can explicitly permit one complete response with a physical size limit. Set the policy before loading the source:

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
    .set_gaussian_streaming_resource_policy(resources)?;
```

`AcceptBounded` is a development fallback, not a deployment substitute: it downloads and retains the complete object, giving up the network and memory advantages of Range streaming. See the [MGS deployment guide](https://panxinmiao.github.io/myth-gaussian-toolchain/guide/deploy-mgs) for server and CDN verification.

## Run the MGS-first streaming example

`gaussian_lod_streaming` is the native MGS LOD and presentation showcase. Streamed SOG remains available in the same UI as a compatibility comparison:

```powershell
cargo run --release --example gaussian_lod_streaming --features 3dgs-sog
```

On Native, open a packed `.mgs`, a loose `.myth-gaussian-stream.json`, or a directory containing one loose MGS root manifest. An SSOG directory or `lod-meta.json` is also accepted. A command-line path and `MYTH_GAUSSIAN_ASSET` remain available for automatic startup.

The example retains the current view until a replacement source finishes its coarse bootstrap. Cancelling the picker or failing a load does not clear the displayed scene. Its initial camera derives a robust weighted frame from MGS Regions or SSOG leaves rather than letting a few distant floaters dominate the complete AABB.

Build the WASM Gallery version with:

```powershell
cargo xtask build-gallery --release --only gaussian_lod_streaming
```

Open `viewer.html?example=gaussian_lod_streaming` and enter a hosted `.mgs`, loose MGS manifest, or `lod-meta.json` URL. `#content=<percent-encoded asset URL>` remains available for automatic launch. Browser file pickers cannot grant a loose manifest access to sibling files, so loose streams must be hosted over HTTP.

## Web launch and deployment checklist

The Web Viewer accepts visual and collision sources through the URL fragment:

```text
#content=<Gaussian or Package URL>&voxel=<voxel URL>&spz-frame=splat-transform-raw-rdf
```

Encode each value as a URL. Fragments are not included in the hosting server request target or Referer, making them preferable for signed asset URLs. The legacy page-query form is suitable only when the asset URL has no query or fragment of its own.

Before publishing:

- Serve asset URLs over HTTP(S), without username/password URL userinfo.
- Do not mix HTTP assets into an HTTPS page.
- Provide a direct final HTTPS URL. Myth's browser fetch path rejects redirects because the target cannot be inspected before the browser follows it.
- Configure correct byte ranges for packed MGS and test a request against the deployed CDN.
- Serve loose MGS and Package manifests with all sibling resources under their expected relative paths.
- Consider `Referrer-Policy: no-referrer` when signed URLs are used.
- Do not enable third-party transport trace logging around secrets; Myth redacts its own URL logs but cannot sanitize a dependency's earlier output.
- Treat `AssetReadCancellation` as cancellation of one read operation, not cancellation of a shared `AssetServer` handle.

Each HTTP request currently has a 30-second deadline. The WASM backend targets browser main-thread execution; Node.js and WebWorker execution are outside the supported runtime matrix.

## Related documentation

- Runtime design and ownership → [Gaussian Runtime Architecture](/architecture/gaussian-runtime)
- Camera framing, navigation, and picking → [Viewer and navigation](/advanced/3dgs-viewer-navigation)
- MGS authoring → [Author MGS](https://panxinmiao.github.io/myth-gaussian-toolchain/guide/author-mgs)
- MGS deployment → [Deploy MGS](https://panxinmiao.github.io/myth-gaussian-toolchain/guide/deploy-mgs)
- Gaussian Packages → [Publish a Package](https://panxinmiao.github.io/myth-gaussian-toolchain/guide/publish-package)
- Normative MGS contract → [MGS 1.0 Freeze Candidate](https://panxinmiao.github.io/myth-gaussian-toolchain/specifications/mgs/1.0-fc)
