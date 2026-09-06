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
    M["Legacy PlayCanvas voxel<br/>experimental MCS range snapshots"] --> N["CharacterCollisionQuery<br/>coverage-driven Walk"]
```

## 2. Assets and Runtime Pages

`GaussianAsset` stores point count, bounds, SH degree, rendering settings, and ordered pages. It is not a lowest-common-denominator structure that forces every source into the same expanded layout.

- Direct PLY, NPZ, and SPZ loading produces compact `MythPackedV1` runtime pages. SPZ v4 degree-4 assets preserve and render all 25 SH coefficients; other source formats keep their own declared SH constraints.
- Static and streamed SOG use `CodebookQ16` runtime pages, preserving the source's quantized sharing relationships.
- MGS binds validated Regions and Representations to compact runtime pages. Representation bounds permit culling at the selected LOD, while the resource decoder reconstructs the canonical page/table data expected by the existing GPU path.
- Expanded `GaussianCloud` is a CPU reference DTO. It enters the runtime model only through the explicit `GaussianCloud::try_pack_myth_packed_v1()` adapter; new programmatic producers should prefer `GaussianPackedV1Builder`.

The normal loading path does not expand an entire source and then recompress it. `GaussianAsset::expand_for_reference()` substantially increases CPU memory use and is intended for export, debugging, and conformance work rather than rendering or per-frame use.

MGS page codecs, resource encodings, and Loose/Packed transport are deliberately independent format contracts. The runtime dispatches them only after the manifest and owning context have been validated, but their byte layout belongs in the normative [MGS specification](https://panxinmiao.github.io/myth-gaussian-toolchain/specifications/mgs/1.0-fc), not in the Engine architecture guide.

MGS remains a pre-release, current-schema-only format. The runtime rejects earlier experimental assets; recook them with the matching Toolchain when the schema changes rather than relying on a legacy decoder path.

SOG v2 source semantics are defined by PlayCanvas's [format specification](https://developer.playcanvas.com/user-manual/gaussian-splatting/formats/sog/). MGS is an independent Myth format and is not endorsed by PlayCanvas. SplatTransform's [MIT license](https://raw.githubusercontent.com/playcanvas/splat-transform/main/LICENSE) does not license converted scene content; asset licensing remains an independent Package and deployment concern.

A page is a transfer unit between the CPU asset and GPU source residency, not an independent transparency layer. Small static assets that fit device limits may merge physical residency units to preserve a low-overhead fast path.

## 3. Render World, Residency, and Per-View Worksets

`PersistentRenderWorld` stores only each Gaussian instance's handle, visibility, and world transform. Asset contents and GPU buffers are managed by the renderer-owned `GaussianRenderDomain`, so the scene remains the sole authority for instance state and Render World does not need to retain asset copies.

Compact source pages remain resident on the GPU across frames. Upload and eviction are controlled by `RendererSettings::gaussian_residency`; new residency state is published only for successfully submitted frames. A failed or abandoned render-graph attempt cannot mutate persistent state.

Semantically compatible instances in the same view share a `GaussianViewWorkset`. The renderer performs one point-global sort and one indirect draw for the workset, correctly handling spatially interleaved splats from different pages or instances. Because the workset is camera-dependent, it remains an RDG transient rather than entering persistent Render World state.

The main transparency path sorts back-to-front by squared world-space camera distance and uses premultiplied source-over blending. Each projected Gaussian uses the KHR three-sigma local support and the unrenormalized `exp(-0.5 * r²)` kernel. MGS fixes its runtime basis to identity. An MGS document without filtering Extensions uses the strict KHR core footprint; the required `MYTH_gaussian_filtering` Extension may explicitly add a positive screen-space covariance variance, with either dilation-only or determinant opacity compensation. Direct PLY/SOG/NPZ/SPZ adapters retain their explicit compatibility settings.

MGS schema 0.13 introduces deterministic root `extensionsUsed`, `extensionsRequired`, and `extensions` declarations. Unknown required Extensions fail closed. Unknown optional object payloads may be ignored by runtime consumers, but remain authenticated canonical Manifest content and are retained by schema-level parse/serialize tools. Extension names and declaration lists use portable, lexically ordered spelling; nested payload objects are serialized in lexical key order. A payload may list ordinary Resources through its reserved `resources` array, and every Resource must still have exactly one Page, SharedTable, or Extension owner.

`RendererSettings::gaussian_workset` sets the per-view limit requested by the application; the final capacity is also constrained by actual device limits. The number of points the runtime can load and the number it can preprocess, sort, and draw in one frame are therefore separate concepts.

`PreserveReferenceDensity` allocates workset quota in each Region's desired post-LOD population domain. The active Representation maps that Region-owned quota to its Pages with stable nested sampling, so an atomic active-level transition does not shift other Regions' reference intervals or source-index selections. Budget changes grow or shrink nested samples instead of generating unrelated samples each frame: constrained targets lose spatial density, not temporal identity. Native and WASM may retain different default capacities without changing this stability contract.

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
workset. `GaussianLodConstraint::Progressive` is the instance default. A fully
CPU-decoded and GPU-resident desired closure can activate directly. A cold
start instead selects the coarsest authored Representation whose projected
error does not exceed `progressive_bootstrap_max_error_pixels`, rather than
unconditionally starting at the coarsest tier, and refines one stored tier per
atomic switch. `Adaptive` targets the camera-optimal tier directly, and
`CoarsestOnly` pins an independently selected stream. Coarsening may converge
in one switch, and a single-level MGS naturally performs only one transition.

MGS logical selection is view/instance-owned. Two nodes that share one handle
may independently use `Adaptive`, `Progressive`, or `CoarsestOnly`; two cameras
may also hold different active levels. This independence does not duplicate
physical data: overlapping Representation closures share the same decoded and
GPU-resident Pages. A Region that briefly exits the frustum retains its active
and target leases for at most `visibility_grace_frames`, but immediately stops
drawing and does not touch or refresh GPU residency. This bounded grace avoids
restarting cold bootstrap after a quick camera reversal. Explicitly hidden or
removed instances release their view state immediately, while other stale
inactive views remain bounded by the runtime TTL.

Authored-error LOD thresholds use per-view, per-instance, per-Region temporal
hysteresis. The previous pre-budget camera+hysteresis Representation is retained
while the coarser tier's projected error remains inside the configured dead
band. The scene-wide budget pass separately produces the authoritative desired
tier, so budget-driven coarsening takes effect immediately without seeding
history. Removing pressure from other instances or fixed content therefore
recovers the temporal tier on the next plan.
Changing the instance constraint, selection-policy thresholds, or scene splat
budget invalidates that history without discarding active/target leases.
Unknown-error distance fallback remains stateless.

## 5. Hybrid Rendering

The Gaussian pass reads the depth buffer produced by opaque geometry and composites before post-processing such as Bloom and Tone Mapping. Traditional meshes and Gaussian content therefore share the same depth and final colour pipeline.

`GaussianColorSpace::{SrgbRec709Display, LinRec709Display}` mirrors the KHR asset colour-space vocabulary. A view independently selects its blend semantics through `GaussianCompositingDomain`. The default `ReferenceEncoded` converts every instance to the sRGB/Rec.709 display domain with the exact piecewise transfer function, blends one globally sorted Gaussian layer, and resolves that complete layer to linear premultiplied HDR. `LinearLight` instead converts each splat to scene-linear light during preprocess for HDR, fog, and native lighting.

The compositing domain is a view contract, not a per-asset workset category. Both modes therefore retain one workset, one point-global sort, and one indirect draw; the old split that lost ordering across colour spaces is not restored. `ReferenceEncoded` guarantees the training-style blend within the Gaussian layer. Exact display-referred composition against an arbitrary HDR background would require a later background-aware resolve.

## 6. Independent Voxel and Walk Boundary

Walk collision is not another Gaussian page encoding. The implemented path
loads a complete PlayCanvas/SplatTransform voxel 1.1 companion as an independent
`VoxelCollisionAsset`, retains its compressed sparse voxel octree, and consumes
it through `CollisionQuery`, `CharacterCollisionQuery`, and `WalkControls`.
The resident legacy path keeps its complete-load and automatic lattice-spawn
convenience behavior. Experimental MCS provides the streamed alternative.

PlayCanvas voxel data is expressed in the PlayCanvas render frame. Applications
compose `Gaussian node transform * playcanvas_voxel_to_gaussian_render_local_transform()`;
this one-time 180-degree Y companion adapter maps directly into the canonical
render-local frame shared with rendering and does not depend on the asset's
decoded source basis. Character collision accepts arbitrary rotation with
uniform scale and no shear. A world-vertical capsule becomes an oriented
source-local capsule for analytic queries, preserving world-Y gravity without
rebaking the collision asset. Non-uniform scale remains unsupported.

The experimental, pre-release Myth Collision Stream (MCS) extends this
independent boundary rather than the Gaussian page model. Its schema, decoded
snapshot queries, authenticated range manager, cloneable RAII region demands,
and Package 0.17 bootstrap are implemented. A ready demand pins a complete
spatial page closure; queries remain synchronous and operate only on immutable,
fully covered snapshots. `Pending` is explicitly unavailable coverage, never
empty space, and missing pages must not become false-negative collision
answers.

MCS is authored directly in Myth Gaussian render-local coordinates. Package
0.17 applies its authored `resourceToPackage` without the PlayCanvas Y-rotation
adapter, authenticates Header + Metadata + Root through `packedIndexDigest`,
checks the complete catalog length, and binds the MCS source digest to the
Package's MGS visual root. This bounded bootstrap is not query readiness.
`AssetServer` schedules one bounded worker per Package source, while
`MythCollisionWalkSession` plans current/swept capsule coverage and holds the
complete movement frame until the required immutable snapshot is ready. MCS
spawn uses a finite explicit candidate list rather than an unbounded lattice
search. See
[Myth Collision Stream Architecture](/architecture/myth-collision-stream) for
the current/target split and validation gates.

This separation gives visual assets, camera-dependent Gaussian worksets, and
navigation collision independent lifecycles. It also lets applications replace
the controller or collision source without changing the Gaussian resource
model.

## 7. Transient center clipping

`GaussianInstance::clip` accepts a validated `GaussianClip` or `None`. Bounds
are an inclusive AABB in canonical Gaussian render-local coordinates, before
the scene-node transform. Edit it through `Scene::edit_gaussian_instance` so
the render-world mutation is tracked. Clearing it restores the original asset.

The preprocess shader tests each decoded center before reveal animation,
for every encoding and every subsequently streamed LOD page. A source-basis
matrix performs the coordinate conversion; the filter does not approximate
a rotated local box with a larger world AABB. Covariance tails can cross the
box, and coarse LOD representatives can differ from the native source centers.
The filter shares the main/shadow preprocess path and participates in shadow
cache fingerprints and visual-pick provenance. Reveal animation remains independent.

This is a rendering/edit-preview capability only. It does not mutate MGS,
change a Package manifest, remove Marker records, or crop collision resources.
Publishing/exporting edited geometry requires an explicit authoring operation.

## 8. Extension Principles

Future capabilities should build on the current stable boundaries:

- A new file format can introduce a new page encoding without changing the scene API.
- Offline tooling can package the implemented PlayCanvas voxel companions. The
  pre-release MCS schema, pages, and Package 0.17 binding extend the independent
  collision lifecycle rather than Gaussian runtime selection semantics. Authoring
  providers and quality policy belong to the independent
  [Myth Gaussian Toolchain](https://panxinmiao.github.io/myth-gaussian-toolchain/).
- A second neural representation should first be integrated as a real implementation; only then should shared residency, camera preparation, temporal-state, and composition interfaces be promoted into general abstractions.

## Related Documentation

- Load and configure Gaussian assets → [3DGS Hybrid Rendering](/advanced/3dgs-integration)
- Build and deploy MGS and Gaussian Packages → [Myth Gaussian](https://panxinmiao.github.io/myth-gaussian-toolchain/)
- Understand native streaming collision status and remaining Walk boundary → [Myth Collision Stream Architecture](/architecture/myth-collision-stream)
- Understand persistent scenes and frame composition → [Render Paths & Frame Composer](/architecture/rendering-pipeline)
- Understand per-frame resource dependencies → [Render Graph](/architecture/render-graph)
