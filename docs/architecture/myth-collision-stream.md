# Myth Collision Stream Architecture

> Status: experimental, pre-release implementation. The MCS 0.1 wire/query
> core, Toolchain writer, authenticated file/HTTP range manager, Gaussian
> Package 0.17 binding, and coverage-driven Walk path are implemented. The
> format is not yet a stable release contract; applications must still choose
> explicit cache, retry, and fallback policy.

Myth Collision Stream spatially streams navigation collision without coupling
collision data to Gaussian rendering pages. This record describes the current
pre-release implementation and the remaining application-level boundary. It
is not the normative byte-format specification, and Package bootstrap alone
does not make an `.mcs` asset ready for unrestricted queries or Walk.

## 1. Current and Target Boundaries

| Area | Implemented now | Remaining before supported Walk use |
| --- | --- | --- |
| Physical format | PlayCanvas voxel 1.1 plus Toolchain-authored, pre-release authenticated MCS 0.1 packed pages | Stable release/version policy |
| CPU residency | Resident PlayCanvas SVO, or an authenticated MCS index with per-source bounded decoded-page cache | Application-wide memory-pressure policy and aggregated diagnostics |
| Query | Resident queries plus immutable complete pinned `MythCollisionSnapshot` point, ray, sphere, and capsule queries | Application-specific planners for query kinds beyond the Walk contract |
| I/O | Complete legacy loads; bounded file/HTTP MCS Range reads; one queued worker per Package source | Optional retry policy and cross-source scheduling policy |
| Package | Package 0.17 typed MCS companion emitted by the Toolchain; strict legacy 0.15 PlayCanvas read compatibility | Deployment policy for servers that do not honor Range |
| Coordinates | Legacy PlayCanvas Y adapter; MCS authored transform is preserved directly; Walk shares the verified transform | Tilted gravity or non-uniform capsule transforms, if required |
| Walk | Coverage planning, background demand resolution, frame rollback/hold, explicit streamed spawn, and Viewer integration | Product-specific navigation policy beyond straight-line Point-and-Go |

The current `VoxelCollisionAsset` path remains a valid resident backend. MCS
does not redefine PlayCanvas voxel 1.1, and the first MCS implementation must
not silently change existing companion transforms or query results.

## 2. Ownership and Execution Model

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

## 3. Readiness Is Part of Collision Correctness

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

## 4. Pre-release Format and Coordinate Contract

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
Its full closed bounds participate in authenticated Page coverage; an absent
Page still holds the entire movement transaction. Non-uniform scale and tilted
gravity remain separate query-model changes, not MCS transport features.

## 5. Engine Boundaries

The smallest intended implementation keeps schema, decoded query data, and
transport ownership separate:

| Crate/path | Responsibility | Status |
| --- | --- | --- |
| `crates/myth_resources/src/voxel_collision.rs` | Resident PlayCanvas voxel asset and queries | Implemented; retained as legacy backend |
| `crates/myth_gaussian/src/collision/` | MCS schema, packed layout, limits, integrity, canonical validation | Implemented, pre-release |
| `crates/myth_resources/src/myth_collision.rs` | Decoded page representation and immutable synchronous query snapshot | Implemented, pre-release |
| `crates/myth_assets/src/collision_stream.rs` | Async reads, queued demand coalescing, pins, source generations, cache admission, retirement | Implemented per source; no global registry by design |
| `crates/myth_assets/src/server.rs` | Range configuration, Package-owned source bootstrap, and per-source background worker launch | Implemented, pre-release |
| `crates/myth_gaussian/src/package.rs` | Package 0.17 typed MCS companion and strict legacy 0.15 reader | Implemented, pre-release |
| `crates/myth_assets/src/package.rs` | Bootstrap transaction, source binding, clone-shared retirement lease, direct MCS transform | Implemented, pre-release |
| `crates/myth_app/src/walk_controls.rs` | Format-independent movement, bounded recovery, streamed rollback, and explicit spawn-query boundary | Implemented |
| `crates/myth_app/src/walk_streaming.rs` | Package MCS coverage planning, active/pending working sets, and synchronous Walk transaction | Implemented, pre-release |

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
2. **MCS core (implemented, pre-release).** Shared schema validation, decoded
   page queries, the independent range manager, RAII region demands, immutable
   snapshots, and explicit Pending/Ready/Failed/Stale state are present.
3. **Package binding (implemented, pre-release).** Package 0.17 authenticates
   and publishes an MCS index/bootstrap without downloading all Pages, binds
   it to the exact MGS visual source, and clone-shares terminal retirement.
   Package 0.15 remains readable only for its legacy PlayCanvas companion
   contract. The authored MCS `resourceToPackage` is applied directly.
4. **Walk integration (implemented, pre-release).** `MythCollisionWalkSession`
   plans current and swept capsule coverage, queues background demands, keeps a
   covered active snapshot while prefetching the next region, and holds the
   complete controller frame when required coverage is not ready. Streamed
   spawn consumes a finite list of explicit world-space eye candidates.
5. **Viewer integration (implemented, pre-release).** The Viewer uses a rendered
   Gaussian pick only as an explicit candidate; authenticated MCS collision
   remains the spawn and movement authority. It presents pending/failure
   feedback, falls back explicitly, and drops session leases when collision is
   switched or removed. Detailed cache statistics remain available through the
   session API rather than the current Viewer UI.

The resident PlayCanvas path retains its `spawn_near_voxel` convenience API.
The MCS path deliberately does not infer a whole-lattice search: applications
or the Viewer provide a bounded candidate, then the same format-independent
movement core validates it against complete authenticated coverage.

## 7. Validation Gates

MCS is not considered supported until all of these boundaries are exercised:

- canonical header/index/page validation rejects overflow, overlapping ranges,
  oversized decode claims, unknown versions, and digest mismatches;
- the canonical Toolchain-produced fixture exercises two independently
  authenticated Pages; resident/dense expectations and MCS agree on point,
  ray, sphere, capsule-overlap, and capsule-cast results at page boundaries;
- missing pages, stale generations, and dropped demands never report clean
  space;
- concurrent overlapping demands share reads and pins, and only unpinned pages
  are evicted under the configured CPU budget or memory pressure;
- file and real HTTP range transports load a bounded bootstrap and do not fetch
  the complete companion before the first regional query;
- Package rollback, clone/drop ownership, collision replacement, and failed
  bootstrap cannot publish or retain stale resources;
- Walk is byte-for-byte held while coverage is pending and explicitly falls
  back on terminal stream failure. A closed Page-boundary query remains
  unavailable until both Pages are pinned; authenticated cast and Walk contact
  do not tunnel after their complete closures are ready;
- legacy PlayCanvas files, transforms, Package companions, and Walk tests keep
  their existing results.

## Related Documentation

- Gaussian rendering ownership and the independent collision boundary →
  [Gaussian Runtime Architecture](/architecture/gaussian-runtime)
- Current resident collision and Walk usage →
  [3DGS Viewer Navigation](/advanced/3dgs-viewer-navigation)
- MGS visual streaming lifecycle →
  [3DGS Streaming](/advanced/3dgs-streaming)
