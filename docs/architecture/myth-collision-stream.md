# Myth Collision Stream Architecture

Myth Collision Stream (MCS) loads navigation collision by region independently
of Gaussian rendering pages. MCS 0.1 and its Gaussian Package 0.17 companion
binding are experimental. Use a matching Toolchain to cook collision data.

## Supported sources

| Source | Loading and queries |
| --- | --- |
| PlayCanvas voxel 1.1 JSON/BIN or ZIP | Loads fully as a resident `VoxelCollisionAsset` in PlayCanvas voxel-local coordinates. |
| Packed MCS 0.1 | Loads an authenticated index, then reads and decodes pages on demand. Query snapshots support point, ray, sphere and capsule queries. |
| Gaussian Package | Version 0.17 can bind a typed Packed MCS companion. Version 0.15 is readable with its legacy PlayCanvas companion. |

For a standalone PlayCanvas voxel asset attached to a Gaussian node, construct the
collision query with `node_to_world * playcanvas_voxel_to_gaussian_render_local_transform()`.
The helper rotates the voxel grid 180° around Y into Gaussian render-local space.
For a PlayCanvas companion loaded through a Gaussian Package, the collision
binding’s `resource_to_package()` already includes this rotation. Compose that
binding with the Package’s world transform.

Serve remote Packed assets over HTTP with byte-range support. A Package
bootstrap verifies the source and its index. The application requests
coverage for each region it intends to query and chooses how to handle
transport failure and unavailable coverage.

## Ownership and Execution Model

MCS separates asynchronous transport from synchronous collision authority:

```mermaid
flowchart LR
    A["MCS resource<br/>header · index · pages"] --> B["Package-owned MythCollisionRangeManager<br/>async I/O · validation · decode · cache"]
    B --> C["RAII region demand<br/>page closure + pins"]
    C --> D["immutable query snapshot<br/>complete covered region"]
    D --> E["CharacterCollisionQuery<br/>synchronous overlap + cast"]
    E --> F["WalkControls<br/>coverage plan · hold/rollback"]
    C -. "final lease release" .-> G["unpinned LRU candidates"]
    G --> B
```

The range manager owns source generations, authenticated index state,
single-attempt asynchronous reads, decoded-page sharing, cache budgets, and
eviction. `AssetServer` starts at most one queued worker per Package source;
dropped demands are unlinked without retaining historical futures.
`WalkControls` and collision query methods never perform I/O, wait on a future,
or make transport progress.

A region demand is an immutable, cloneable RAII lease. It names the complete
physical page closure required for a local-space query region. Overlapping
demands share decoded pages and physical pins. Dropping the final lease makes
its pages eligible for the manager's bounded LRU admission eviction; it does
not require an eager cache flush. Pinned pages are not admission-eviction
candidates.

A Package binding owns one manager through its clone-shared
`GaussianPackageAssetLease`. Releasing the final Package clone explicitly
retires that source generation, even when callers retained manager, demand, or
snapshot clones. Direct manager owners may call `retire()`; final manager Drop
also retires. Pending reads are cancelled where the transport permits, late
results are rejected by generation, and retained tokens/snapshots become
stale. There is not yet a global AssetServer collision-handle registry or
replacement API.

## Readiness Is Part of Collision Correctness

MCS distinguishes asset bootstrap from query readiness. Publishing an asset
after its bounded header and index have been authenticated means that spatial
demands can be made; it does not mean every collision query is ready.

A demand exposes four terminally distinct states:

- `Pending`: at least one required page is not decoded and pinned.
- `Ready`: the entire immutable page closure has produced a
  `MythCollisionRangeSnapshot` for synchronous queries.
- `Failed`: transport, integrity, decode, source-generation, or policy
  validation failed.
- `Stale`: the owning source generation was invalidated or retired.

Looking up an unknown or already released token produces the separate
`Missing` observation rather than inventing a demand state.

`Pending` never means empty space. A missing, stale, or failed page must not
produce `false`, `None`, or a shorter cast as though the page contained no
geometry. The caller must receive an explicit unavailable/not-ready result
before a query snapshot is created, or an explicit query error if readiness is
invalidated. Walk may retain a previously covered safe state, pause constrained
movement, or switch to an application-selected fallback, but it must not move
through unknown space.

A query snapshot covers authenticated local-space tile bounds and retains its
own decoded closure, publication-budget receipt, and source-generation guard;
it does not retain the demand object. The demand pins cache entries while its
leases live. Capsule overlap and casts may only run when the complete shape or
swept-shape bounds lie inside the snapshot coverage. Page boundaries therefore
cannot create collision holes or change contact results.

## Pre-release Format and Coordinate Contract

The MCS wire contract belongs in target-independent schema code, not in the
renderer or AssetServer. It is implemented in
`crates/myth_gaussian/src/collision/`, allowing the Toolchain and runtime to
share canonical validation and content-identity rules.

The pre-release format provides:

- collision-local bounds, voxel or cell resolution, and page-grid metadata;
- a bounded spatial index mapping query regions to deterministic page IDs;
- independently decodable page payloads with explicit decoded-size limits;
- authenticated header/index data and a digest for every page payload;
- checked offsets, lengths, counts, and non-overlap rules for range transport;
- a defined page-boundary closure or halo sufficient for exact cross-page
  point, ray, sphere, and vertical-capsule queries.

The byte layout is pre-release and current-schema-only. Incompatible
experimental assets must be recooked with the matching Toolchain.

Package 0.17 authenticates a Packed MCS companion with a separate
`packedIndexDigest`. That digest covers exactly Header + Metadata + Root, so
the runtime can publish a bounded bootstrap without hashing or downloading the
complete file. The catalog `byteLength` must equal the complete transport
length. Directory Shards and Pages are then authenticated through the Root.
Before publication, authenticated MCS metadata's MGS source index digest must
equal the Package visual's trusted MGS root. `resources[].sha256` remains the
whole-resource catalog identity; it is not substituted for the bounded index
trust anchor.

MCS data is authored directly in Myth Gaussian render-local coordinates. A
Package companion's `resourceToPackage` transform begins in that frame. The
PlayCanvas 180-degree Y canonicalization is neither inferred nor composed for
MCS. Scene/node transforms are applied after the companion transform exactly
as they are for other package-local resources.

Character queries support arbitrary resource rotation with finite non-zero
uniform scale and no shear. World gravity remains along negative Y: the
world-vertical character capsule is inverse-transformed into an oriented
source-local capsule, with analytic overlap and continuous sweep queries.
The authenticated page coverage must include the capsule's full closed
bounds. Missing coverage pauses the entire movement transaction.

## Integrating Walk

`MythCollisionWalkSession` plans coverage for the current capsule and its
movement sweep. It requests pages in the background and uses the active
snapshot while prefetching the next region. When the required region is
unavailable, the controller waits on its last safe state. Choose how the
application reports terminal failures or switches to a fallback.

For streamed spawning, provide a finite list of world-space eye positions.
The Viewer can use a rendered Gaussian pick as a candidate. The collision
snapshot validates the position against complete coverage before it is used.
Resident PlayCanvas users can continue using `spawn_near_voxel`.

## Related Documentation

- Gaussian rendering ownership and the independent collision boundary →
  [Gaussian Runtime Architecture](/architecture/gaussian-runtime)
- Viewer collision loading and Walk →
  [3DGS Viewer Navigation](/advanced/3dgs-viewer-navigation)
- MGS visual streaming lifecycle →
  [3DGS Streaming](/advanced/3dgs-streaming)
