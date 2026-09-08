# Prism Folio runtime assets

An original optical exhibit: three bevelled, folded glass pages held in titanium clamps over an engraved graphite book-spine. An original wavefront diagram behind the glass makes refraction and roughness visible. A curved studio sweep keeps the complete scene opaque.

| File | Purpose |
| --- | --- |
| `prism_folio.glb` | Self-contained geometry, embedded diagram texture, base materials and the 10-second `Folio_Cycle` animation. |
| `studio.hdr` | Original Myth studio environment, shared in design with Myth Orrery. |
| `asset_manifest.json` | Authoring provenance and exported geometry/size counts. |

The GLB is **1,707,416 bytes**, with **19,126 triangles, 24 mesh primitives and 12 materials**. The three optical solids have outward-facing normals; the exported geometry has no degenerate triangles. The animation spans exactly 0–10 seconds with matching endpoints. Capture frames 0–299 at 30 FPS for one loop.

The [shared Myth rig](../../../demo_apps/showcase/scenes/prism_folio/rig.rs) replaces `Glass_Clear`, `Glass_Violet` and `Glass_Amber` with runtime optical materials: IOR 1.52 / 1.48 / 1.65, with roughness 0.03 / 0.24 / 0.025 respectively. Dispersion is enabled only for the amber page; the comparison control changes that material feature while preserving the other optical parameters. Glass does not cast an opaque shadow: this scene does not simulate colored caustics.

All geometry and the diagram are original. The assets use the repository's **MIT OR Apache-2.0** licensing; see [LICENSE-MIT](../../../LICENSE-MIT) and [LICENSE-APACHE](../../../LICENSE-APACHE). No external model, texture or environment download is needed.

The `.blend`, procedural authoring script and intermediate textures are retained locally in Git-ignored `.local-showcase/prism_folio/`. They are deliberately absent from this runtime directory and from Git. A fresh checkout has everything needed to run and capture the scene. Runtime assets remain in `examples/assets/` for stable gallery URLs. See the [viewer instructions](../../../demo_apps/showcase/scenes/prism_folio/README.md).
