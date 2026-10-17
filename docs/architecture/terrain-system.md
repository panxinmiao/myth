# Terrain system design

Status: **implementation in stages**. Design date: 2026-10-18. Original design baseline: `945a9295480a69a410e88957a07702bda08004df`. See the [P0–P2 implementation and validation record](/zh/architecture/terrain-p0-p2-validation) and [terrain tools](/zh/guide/terrain-tools).

The authoritative design is currently maintained in Chinese:

- [System architecture](/zh/architecture/terrain-system): ownership, large-world coordinates, streaming, rendering, collision, materials, surface content and authoring.
- [File format proposal](/zh/architecture/terrain-format): root manifest, region containers, independently readable LOD pages, encodings, validation and publication.
- [Implementation roadmap](/zh/architecture/terrain-roadmap): ordered milestones, dependencies, measurable acceptance and deferred work.

The proposed system combines a regular heightfield with independently streamed height, coverage and material-weight pages. Region containers are separate from the logical terrain asset. Coarse representations are cooked ahead of time and can be decoded without loading full-resolution terrain. Vegetation, roads, water and other surface content retain their own resource identities and loading granularity.

Existing Myth asset I/O, scene mutation tracking, resource identities and render-graph integration provide foundations. P0–P2 introduces the CPU codec/cooker, Terrain assets and instances, scene persistence, range loading and a Mesh adapter. Dedicated terrain rendering, full streaming budgets and dynamic world-origin management remain later milestones.

P0–P2 now demonstrates bounded random access and real loading/eviction in a small native-window and offscreen scene, with scene save/reload and high-address fixtures. Production budgets, seamless LOD transitions and collision remain later milestones. Source data, immutable cooked assets, runtime caches and gameplay persistence have separate ownership.
