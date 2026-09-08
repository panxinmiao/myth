# Memory Grove

A leaning tree holds three loose teal crown layers over a long basalt tray. The sculpted roots, trunk, crossing branches, volcanic soil and small bronze archive tag are ordinary PBR meshes. The leaves are **39,600 real oriented Gaussian surfels**, sampled offline from 2,200 original leaf surfaces and lit by Myth's native Gaussian surface pass.

![Memory Grove rendered by Myth](preview.jpg)

The four-second canopy reveal plays once when the assets finish loading, then rests. This is an independent viewer in the [showcase package](../../README.md), alongside the character portrait, Myth Orrery, Prism Folio and Lantern Court.

## Run and explore

From the repository root:

```powershell
cargo run -p showcase --bin memory_grove --release --features 3dgs
```

Drag to orbit and scroll or pinch to zoom. **Awaken** replays the reveal; **Move light** moves the key along a short repeating arc; **Show points / Show formed** changes the native Gaussian presentation. Pause freezes both reveal and light motion. Reset restores the camera, formed crown and original light. The camera uses OrbitControls' own bounds, approximately ±74° horizontally and 2–81° above the plinth.

| Key | Action |
| --- | --- |
| A | Awaken the canopy once over four seconds. |
| L | Move or hold the key light. |
| P | Switch between points and formed leaves. |
| Space | Pause / resume motion. |
| 1 / 2 | Natural shadows / shadows off. |
| 3 / 4 | Mesh → Gaussian / Gaussian → mesh shadows. |
| R | Restore the camera, formed canopy and original light. |

Expand **Roots & leaves** to compare shadow directions. Every selection fixes the same key-light pose, stops its motion and restores the complete crown. Exposure, environment and fill remain unchanged. Branches → leaves enables mesh casting and Gaussian receiving; leaves → stone enables Gaussian casting and mesh receiving. Natural enables both directions. The oversized studio backdrop receives shadows but never casts them.

Reduced-motion users start with a complete, static crown. Awaken resolves immediately; moving the light selects a static alternate pose. Mobile uses alternate whole source leaves, retaining 19,800 surfels, disables SSAO and Gaussian casting, and uses a 1,024-pixel key shadow map. Its leaves → stone comparison is disabled and the reduced workload is disclosed in the expanded controls. Desktop uses a 2,048-pixel key shadow map. No mobile performance claim has been established.

## Build for the web

```powershell
cargo xtask build-app memory_grove --release
python -m http.server 8767 --bind 127.0.0.1 --directory dist
```

Open [the local viewer](http://127.0.0.1:8767/gallery/memory_grove/) in a WebGPU-capable browser. Serve all of `dist` so shared gallery asset paths resolve. The scene's gallery metadata enables the package's `3dgs` feature for this binary; no additional build-app flag is needed. Its WASM module is built separately, and other scene builds do not require Gaussian support. The viewer supports loading failure, retry, keyboard controls, responsive layout and reduced motion.

## Capture

The viewer and [capture adapter](capture.rs) use the [same scene rig](rig.rs). The capture shows the fully formed tree and a **12-second closed key-light arc**; it does not replay the arrival reveal indefinitely. Frames at times zero and twelve have identical light transforms and presentation. The default palette is `canopy`.

```powershell
cargo run --release --example hero_capture --features 3dgs -- `
    --scene memory_grove --preset canopy --opaque --size 1024 `
    --frames 1 --time 6 --output target/memory_grove_qa

.\scripts\build-hero-video.ps1 -Scene memory_grove -Preset canopy `
    -Opaque -Size 1024 -PosterTime 6
```

The [common script](../../../../scripts/README-showcase-media.md) produces `loop.webm`, `poster.png` and `cover.jpg` in `target/showcase-media/memory_grove`, with source and asset hashes in capture manifests. The adapter applies absolute-time scene motion before each engine update. Captures made before the adapter and rig moved into this package need fresh rendering before `-SkipRender` can reuse them. The editable source remains local; the runtime files in Git are sufficient to reproduce captures.

## Representation and limits

The source is original generated geometry, **not a scene scan or trained radiance field**. Each lenticular leaf is sampled on both faces. Its covariance frame's thin axis follows the analytic surface normal; palette values are known linear Rec.709 albedos encoded as degree-zero SH. Native material baked-radiance strength is zero, so direct, ambient and environment light produce the leaf shading rather than adding light to a prelit photograph.

Myth's native Gaussian material is still an approximate surface model. The scene does not simulate leaf transmission, subsurface scattering, volumetric foliage, GI, or complete equivalence with mesh PBR. Sparse points intentionally have much lower coverage than formed leaves. Dense overlapping leaves can reveal the limits of the representative native surface normal at close range. The tree keeps real mesh/Gaussian depth occlusion and both directional shadow paths.

The [runtime asset notes](../../../../examples/assets/memory_grove/README.md) describe provenance, budgets and the binary format. The local `.blend`, generator, source leaves and intermediate texture maps remain Git ignored in `.local-showcase/memory_grove/`.
