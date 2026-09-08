# Memory Grove runtime assets

Original mesh/Gaussian botanical sculpture for Myth Engine. All geometry, leaf surfaces, bark textures, stone tray and source colour palette were generated specifically for this work in Blender 5.2.1. No external model, scan or photographic texture is used.

| File | Purpose |
| --- | --- |
| `memory_grove.glb` | Solid PBR tree, roots and branches; basalt tray, bronze label, volcanic pebbles and curved studio sweep. Two original bark textures are embedded. |
| `canopy.surfels` | 39,600 offline oriented surface samples from 2,200 original lenticular leaves in three crown layers. |
| `source.json` | Source attribution, exact exported byte counts, geometry budget, format details and SHA-256 hashes. |

The solid asset is **2,067,360 bytes** and **20,466 triangles**. The Gaussian sample file is **1,742,488 bytes**, making the scene-specific runtime payload **3,809,848 bytes**. It also uses the existing 2,097,232-byte original [Myth Orrery studio environment](../myth_orrery/README.md) without duplicating it here. These are asset counts, not measured GPU memory or performance guarantees.

Each source leaf has 18 samples spread over its closed, flattened ellipsoid. Covariance tangent axes form a proper right-handed frame; the thin axis is local +Z and follows the analytic outward normal. Source colours are known linear Rec.709 albedos. The [runtime loader](../../../demo_apps/showcase/scenes/memory_grove/rig.rs) validates header, counts, record sizes, finite positive Gaussian components and palette indices, then encodes `(albedo - 0.5) / 0.2820948` into a shared degree-zero SH table. Canonical coordinates are Myth Y-up. The AABB includes three-sigma support. Mobile keeps every other complete leaf, giving 19,800 surfels.

The small authoring trial has 40 leaves / 720 surfels and is an exact prefix of the full crown. The local trial is validated by the same loader, and its authored normal frames can be compared independently with the source ellipsoid equations. Unit tests cover the trial, full and mobile budgets, normalized orientations, thin covariance axes and malformed inputs.

## Compact source-surface format

All values are little endian. The eight-byte magic is `MGROVE1` followed by a NUL byte, then `u32` sample count and `u32` palette count. The palette contains RGB `f32` triples. Each subsequent **44-byte** record contains position XYZ (`3 × f32`), normalized quaternion WXYZ (`4 × f32`), positive scale XYZ (`3 × f32`), and a palette index (`u32`). Runtime opacity is 0.94. Source palette and covariance are unchanged by presentation or shadow comparisons.

The GLB contains the embedded bark colour and tangent-normal maps. The normal map is derived from an original longitudinal height field rather than from a photograph. Branch UVs follow each tube's length and circumference. The source script also records the original unsampled leaf surfaces in the local Blender file, separately from the solid export collection.

Assets use the repository's **MIT OR Apache-2.0** licensing; see [LICENSE-MIT](../../../LICENSE-MIT) and [LICENSE-APACHE](../../../LICENSE-APACHE). The editable `.blend`, procedural generator, 720-splat trial and intermediate texture maps remain local and Git ignored under `.local-showcase/memory_grove/`. A fresh checkout has everything required to run and capture the scene. Runtime files remain in `examples/assets/` for stable gallery URLs; only this scene's binary requires the showcase package's `3dgs` feature. See [viewer instructions](../../../demo_apps/showcase/scenes/memory_grove/README.md).
