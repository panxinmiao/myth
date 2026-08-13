# Myth Collision Stream Architecture

> Status: planned, pre-release architecture. Myth Collision Stream (MCS) is
> not yet a supported Engine or Package format. The implemented collision path
> remains the fully resident PlayCanvas/SplatTransform voxel 1.1 companion.

Myth Collision Stream is the working design for spatially streaming navigation
collision without coupling collision data to Gaussian rendering pages. This
record fixes the intended ownership and safety boundaries before the wire
format and public API are implemented. It is not a format specification and
does not make an `.mcs` asset deployable in the current runtime.

## 1. Current and Target Boundaries

| Area | Current implementation | MCS target |
| --- | --- | --- |
| Physical format | PlayCanvas voxel 1.1 JSON/BIN or ZIP | Authenticated, independently decodable spatial pages |
| CPU residency | The complete compressed sparse voxel octree is resident before publication | A bounded index is resident; decoded collision pages are cached on demand |
| Query | Synchronous queries against `VoxelCollisionAsset` | Synchronous queries against an immutable, complete, pinned page snapshot |
| I/O | One complete companion load | Asynchronous range/resource reads owned by a collision stream manager |
| Package | Package 0.15 accepts only the two PlayCanvas companion formats | A future Package schema declares a typed MCS companion and its integrity metadata |
| Coordinates | PlayCanvas render frame plus one 180-degree Y adapter | Myth Gaussian render-local coordinates with no PlayCanvas adapter |
| Walk | Generic character motion, with PlayCanvas-specific automatic voxel spawn search | Region demands plus a format-independent query and spawn boundary |

The current `VoxelCollisionAsset` path remains a valid resident backend. MCS
does not redefine PlayCanvas voxel 1.1, and the first MCS implementation must
not silently change existing companion transforms or query results.

## 2. Ownership and Execution Model

MCS separates asynchronous transport from synchronous collision authority:

```mermaid
flowchart LR
    A["MCS resource<br/>header · index · pages"] --> B["AssetServer collision stream manager<br/>async I/O · validation · decode · cache"]
    B --> C["RAII region demand<br/>page closure + pins"]
    C --> D["immutable query snapshot<br/>complete covered region"]
    D --> E["CharacterCollisionQuery<br/>synchronous overlap + cast"]
    E --> F["WalkControls"]
    C -. "final lease release" .-> G["unpinned LRU candidates"]
    G --> B
```

The collision stream manager owns source generations, authenticated index
state, asynchronous reads, retries, decoded-page sharing, cache budgets, and
eviction. `WalkControls` and collision query methods never perform I/O, wait on
a future, or make transport progress.

A region demand is an immutable, cloneable RAII lease. It names the complete
physical page closure required for a local-space query region. Overlapping
demands share decoded pages and physical pins. Dropping the final lease makes
its pages eligible for eviction; it does not require an eager cache flush.
Pinned pages are not memory-pressure eviction candidates.

Removing or replacing the owning collision handle retires its source
generation. Pending reads are cancelled where the transport permits, late
results are rejected by generation, and old demand tokens cannot validate a
new source that reuses the same public handle.

## 3. Readiness Is Part of Collision Correctness

MCS distinguishes asset bootstrap from query readiness. Publishing an asset
after its bounded header and index have been authenticated means that spatial
demands can be made; it does not mean every collision query is ready.

A demand has three conceptual states:

- `Pending`: at least one required page is not decoded and pinned.
- `CpuReady`: the entire immutable page closure is available for synchronous
  queries.
- `Failed`: transport, integrity, decode, source-generation, or policy
  validation failed.

`Pending` never means empty space. A missing, stale, or failed page must not
produce `false`, `None`, or a shorter cast as though the page contained no
geometry. The caller must receive an explicit unavailable/not-ready result
before a query snapshot is created, or an explicit query error if readiness is
invalidated. Walk may retain a previously covered safe state, pause constrained
movement, or switch to an application-selected fallback, but it must not move
through unknown space.

A query snapshot covers a declared local-space region and retains the demand
that pins its closure. Capsule overlap and casts may only run when the complete
shape or swept-shape bounds, including the format-defined boundary halo, lie
inside that coverage. Page boundaries therefore cannot create collision holes
or change contact results.

## 4. Planned Format and Coordinate Contract

The target MCS wire contract belongs in target-independent schema code, not in
the renderer or AssetServer. The planned Engine boundary is
`crates/myth_gaussian/src/collision/`, allowing the Toolchain and runtime to
share canonical validation and content-identity rules.

The pre-release format is expected to provide:

- collision-local bounds, voxel or cell resolution, and page-grid metadata;
- a bounded spatial index mapping query regions to deterministic page IDs;
- independently decodable page payloads with explicit decoded-size limits;
- authenticated header/index data and a digest for every page payload;
- checked offsets, lengths, counts, and non-overlap rules for range transport;
- a defined page-boundary closure or halo sufficient for exact cross-page
  point, ray, sphere, and vertical-capsule queries.

These are architecture requirements, not a frozen byte layout. MCS remains
current-schema-only while it is pre-release; incompatible experimental assets
must be recooked with the matching Toolchain.

MCS data is authored directly in Myth Gaussian render-local coordinates. A
Package companion's `resourceToPackage` transform begins in that frame. The
PlayCanvas 180-degree Y canonicalization is neither inferred nor composed for
MCS. Scene/node transforms are applied after the companion transform exactly
as they are for other package-local resources.

The first runtime may retain the current character-query transform limits:
finite non-zero uniform scale, no shear, and a local Y axis parallel to world
Y. Supporting tilted gravity or non-uniformly transformed capsules is a
separate query-model change, not an MCS transport feature.

## 5. Planned Engine Boundaries

The smallest intended implementation keeps schema, decoded query data, and
transport ownership separate:

| Crate/path | Responsibility | Status |
| --- | --- | --- |
| `crates/myth_resources/src/voxel_collision.rs` | Resident PlayCanvas voxel asset and queries | Implemented; retained as legacy backend |
| `crates/myth_gaussian/src/collision/` | MCS schema, packed layout, limits, integrity, canonical validation | Planned |
| `crates/myth_resources/src/myth_collision.rs` | Decoded page representation and immutable synchronous query snapshot | Planned |
| `crates/myth_assets/src/collision_stream.rs` | Source registry, async reads, demand coalescing, pins, cache policy, retries, pruning | Planned |
| `crates/myth_assets/src/server.rs` | Public load, demand, snapshot, policy, and memory-pressure entry points | Planned extension |
| `crates/myth_gaussian/src/package.rs` | Typed MCS companion in a future Package schema | Planned extension |
| `crates/myth_assets/src/package.rs` | Bootstrap transaction, binding lease, and format-specific transform handling | Planned extension |
| `crates/myth_app/src/walk_controls.rs` | Format-independent movement and spawn-query boundary | Partly implemented; migration required |

The collision manager should reuse the existing `AssetReader` range and
cancellation facilities and the proven source-generation/RAII lifecycle
pattern used by MGS. It remains an independent manager and cache: collision is
a CPU query authority with fail-closed coverage semantics, not a renderer-owned
Gaussian Representation.

## 6. Package and Walk Migration

Migration is staged so legacy deployments keep working throughout:

1. **Resident baseline (implemented).** Continue accepting PlayCanvas voxel
   1.1 JSON/BIN and ZIP. Preserve the existing Y-rotation adapter and complete
   load-before-publication behavior.
2. **MCS core (planned).** Add shared schema validation, decoded page queries,
   the independent collision stream manager, region demands, and explicit
   readiness. No Package or automatic-spawn claim is made at this stage.
3. **Package binding (planned).** Add a new typed MCS companion in a future
   Package schema. Authenticate and publish its index/bootstrap without
   downloading all pages. Retain legacy Package read compatibility. Apply the
   authored MCS `resourceToPackage` directly, without the PlayCanvas adapter.
4. **Walk integration (planned).** Request coverage for the current and swept
   capsule before constrained movement. Replace the PlayCanvas-specific
   automatic lattice search with a format-independent spawn contract, or use
   explicit application-provided candidates until that contract is ready.
5. **Viewer and diagnostics (planned).** Expose bootstrap, demand, ready,
   failure, cache, and cancellation state without presenting bootstrap as Walk
   readiness. Switching or removing collision drops the corresponding leases.

The existing movement core already consumes `CharacterCollisionQuery`, but
`TransformedCollision` and `spawn_near_voxel` still expose resident voxel
assumptions. Their migration must preserve the current PlayCanvas implementation
as one backend rather than replacing its data layout in place.

## 7. Validation Gates

MCS is not considered supported until all of these boundaries are exercised:

- canonical header/index/page validation rejects overflow, overlapping ranges,
  oversized decode claims, unknown versions, and digest mismatches;
- resident and MCS encodings of the same fixture agree on point, ray, sphere,
  capsule-overlap, and capsule-cast results, including page boundaries;
- missing pages, stale generations, and dropped demands never report clean
  space;
- concurrent overlapping demands share reads and pins, and only unpinned pages
  are evicted under the configured CPU budget or memory pressure;
- file and HTTP range transports load a bounded bootstrap and do not fetch the
  complete large companion before the first regional query;
- Package rollback, clone/drop ownership, collision replacement, and failed
  bootstrap cannot publish or retain stale resources;
- Walk remains blocked or explicitly falls back while coverage is pending, and
  crosses page boundaries without tunnelling after the full sweep closure is
  ready;
- legacy PlayCanvas files, transforms, Package companions, and Walk tests keep
  their existing results.

## Related Documentation

- Gaussian rendering ownership and the independent collision boundary →
  [Gaussian Runtime Architecture](/architecture/gaussian-runtime)
- Current resident collision and Walk usage →
  [3DGS Viewer Navigation](/advanced/3dgs-viewer-navigation)
- MGS visual streaming lifecycle →
  [3DGS Streaming](/advanced/3dgs-streaming)
