# Myth Orrery

An original mechanical artifact for Myth Engine: porcelain shells surround a blue energy core, with rotating brass gimbals, midnight enamel, engraved indices and a basalt pedestal. Its silhouette and 12-second motion form the Myth Orrery showcase and documentation homepage hero, alongside the separately retained character showcase.

All geometry, glyphs, materials and the studio HDR were authored procedurally in Blender for Myth. No third-party model or environment downloads are required. These runtime assets use the repository's **MIT OR Apache-2.0** licensing; see [LICENSE-MIT](../../../LICENSE-MIT) and [LICENSE-APACHE](../../../LICENSE-APACHE).

| File | Purpose |
| --- | --- |
| `myth_orrery.glb` | Runtime asset: geometry, PBR materials and animation; standard glTF Y-up. |
| `studio.hdr` | Original 1024 × 512 Radiance environment used for Myth's image-based lighting. |
| `asset_manifest.json` | Generated provenance, size and geometry counts. |

The current GLB is **4,872,076 bytes**, with **119,649 triangles, 42 mesh primitives and 10 materials**. `Orrery_Cycle` spans exactly **0–12 seconds**. At 30 fps, capture frames 0–359 for one loop; the exported endpoint at 12 seconds closes the animation. The artifact's center is `(0, 3, 0)` in Myth coordinates.

## Authoring and runtime assets

The editable `.blend`, Blender generator and authoring previews are retained locally in the Git-ignored `.local-showcase/myth_orrery/` directory. They are intentionally excluded from the engine repository and web asset directory. A fresh clone contains everything needed to run and capture the scene, but does not contain its Blender authoring project.

This export was made with Blender 5.2.1. Geometry is grouped by material and animated parent, with UV coordinates for tangent-space anisotropy and triangulated faces. After local authoring, copy only the GLB, HDR and runtime manifest into this directory. Validate the final appearance with an actual Myth capture:

```powershell
cargo run --release --example hero_capture -- `
    --size 1024 --frames 1 --opaque --time 1.5 --output target/orrery_qa
```

Myth supplies the final camera, lighting and color treatment through the [shared Orrery scene configuration](../../../demo_apps/showcase/scenes/myth_orrery/rig.rs). The scene uses PBR coatings and anisotropy, a small transmissive crystal, direct shadows, IBL, SSAO and restrained bloom. SSR, SSGI and subsurface scattering are disabled. See the [showcase instructions](../../../demo_apps/showcase/scenes/myth_orrery/README.md) for interaction, web builds and homepage media. This asset directory stays in `examples/assets/` to preserve shared gallery URLs while scene code lives in the showcase package.
