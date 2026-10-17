# Myth terrain offline tools

This crate implements the CPU portion of the draft terrain format. Offline
construction and complete validation load all decoded pages; use the asset-layer
page reader for runtime streaming. Passing `check` does not prove rendering,
collision, or native-window acceptance.

```powershell
cargo run -p myth_terrain --bin myth-terrain -- fixture target/terrain-fixture
cargo run -p myth_terrain --bin myth-terrain -- check target/terrain-fixture/cooked.myth-terrain --source target/terrain-fixture/source.myth-terrain
cargo run -p myth_terrain --bin myth-terrain -- fixture target/terrain-high-address --high-address
```

The fixture creates `samples.json`, a normalized `source.myth-terrain`, a cooked
root, a digest-named recipe, and immutable `terrain-objects/` containers. It uses
32 geometry cells and 64 weight cells per tile, two normal regions, an overview
container, a sloped surface, an isolated peak, and a hole across a tile boundary.
The high-address fixture is small data located at large positive and negative
coordinates; it does not allocate the intervening world.

## Import measured or externally generated samples

Edit the fixture's `samples.json`, or export the following JSON from another tool:

| Field | Meaning |
| --- | --- |
| `tile_cells`, `weight_cells` | N and W, powers of two; weights may be finer than geometry |
| `tile_origin: [x,z]` | Integer tile address of the lower corner |
| `tile_count: [x,z]` | Positive number of tiles |
| `cell_size_m: [x,z]` | Horizontal sample spacing in meters |
| `height_quantum_m` | Vertical quantization step; nearest, ties-to-even rounding |
| `heights_m` | X-fast row-major meter values; `(tiles_x*N+1)*(tiles_z*N+1)` values |
| `coverage` | Optional X-fast cell values: 0 solid, 1 hole, 2 outside; defaults to solid |
| `layers` | Optional sorted layer definitions; defaults to one `ground` slot |
| `weights` | Required for multiple layers; layer-major bytes over `(tiles_x*W+1)*(tiles_z*W+1)` samples, summing to 255 per sample |
| `dataset_id`, `grid_id` | Optional stable UUIDs; generated when omitted |
| `region_lod` | Region exponent K, default 1 |

```powershell
cargo run -p myth_terrain --bin myth-terrain -- import survey.json source.myth-terrain
cargo run -p myth_terrain --bin myth-terrain -- cook source.myth-terrain cooked.myth-terrain --max-lod 2
cargo run -p myth_terrain --bin myth-terrain -- check cooked.myth-terrain --source source.myth-terrain
```

`--raw` selects uncompressed cooked payloads. The source root must remain separate
from the cooked root. Quantization is intentional; preserve the original input
when that precision matters. Input PNG/EXR/RAW conversion is not implemented;
JSON imports actual sample values rather than a built-in procedural generator.

Complete checking verifies page coverage, shared samples, nested heights and
weights, hole reduction, height bounds, and conservative geometric/coverage error.
Providing the exact source additionally verifies its root digest and every LOD0
value. Without it, the report explicitly says source correspondence is unverified.

## Publication and current tool limits

Each container is written under its SHA-256 name, flushed, and reused only when
its existing bytes match. A candidate root is decoded and checked before a
same-directory rename replaces the active root. Old objects remain for existing
readers and recovery; garbage collection is intentionally separate. Tests inject
interruptions after container writes and immediately before root replacement.
These tests establish process-interruption recovery, not a simulated power-loss
guarantee for every operating system or filesystem.

The offline CLI supports local dependencies only. Its import budget is 16 Mi
samples, its complete-check budget is 65,536 page coordinates, and retained decoded
payloads are limited to 512 MiB (not a process-peak guarantee). It rejects
rewriting source extensions or external content because their dependency semantics
are not implemented by this first cooker. Production-size out-of-core cooking,
interactive editing, vegetation, and material filtering are later stages.
