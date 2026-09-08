# Lantern Court / 灯火阶庭

An original architectural showcase for Myth Engine: a vermilion portico, two basalt archive walls and a folded bronze-railed stair connecting three levels. The lantern room completes the skyline. Geometry and embedded basalt roughness/normal textures are original Blender work.

![Lantern Court rendered by Myth](preview.jpg)

```powershell
cargo run -p showcase --bin lantern_court --release
cargo xtask build-app lantern_court --release
```

The web controls switch **Night / Dawn**, replay **Follow the light**, visit **The court / The threshold / The lantern**, pause the guide and reset the view. Open **Where the light falls** to toggle only the courtyard wall lamps. Drag to orbit; scroll or pinch to zoom. Keyboard: `1`/`2` lighting, `G` guide, `Space` pause, `V` next dock, `L` courtyard lamps, `R` reset.

The default composition is already illuminated. Guide is a single ascent that settles at six seconds; it does not replay indefinitely. Pausing freezes its actual light intensities and diffuser material state. Reduced motion starts paused. The camera remains under user control, with three fixed docks and internal OrbitControls limits; no camera path overrides a drag. Loading failures expose a retry link, with a bounded 90-second startup timeout.

The desktop rig has **28 finite-range local lights**: twenty riser lights, three roof lights, one entrance light and four courtyard wall lamps. Night enables a shadow-casting roof spotlight and entrance point light; Dawn switches to a single shadow-casting sun. The mobile tier uses ten local lights and one shadow light, FXAA and no SSAO. Device detection selects the tier; these are configuration budgets, not measured mobile performance claims.

Visible diffuser emission marks each lamp. Nearby surfaces are illuminated by corresponding real lights at the named Blender anchors. Courtyard A/B affects only the four wall fixtures (two lights in the mobile tier). It does not alter the environment, exposure, stair, portico or roof. There is no baked lighting, real-time GI, volumetric beam or mirror reflection claim. Unshadowed local lights use short ranges to limit light bleeding; this is an open architectural cutaway, not a complete enclosed interior.

The [shared rig](rig.rs) and [capture adapter](capture.rs) live beside this viewer in the [showcase package](../../README.md). Lantern Court keeps its own binary, WASM module and `/gallery/lantern_court/` URL. The adapter supplies a deterministic 12-second light sequence to the common media capture pipeline. It shares the original Myth Orrery studio HDR. At six seconds all fixtures are lit; the second half fades back to the opening state for a seamless capture loop.

```powershell
./scripts/build-hero-video.ps1 -Scene lantern_court -Preset night -PosterTime 6 -Opaque
```

The [shared media workflow](../../../../scripts/README-showcase-media.md) describes output paths and validation. Captures made before the adapter and rig moved need fresh rendering before `-SkipRender` can reuse them.

Runtime asset provenance and counts are in the [asset manifest](../../../../examples/assets/lantern_court/asset_manifest.json). The `.blend`, deterministic generator and source textures stay locally in Git-ignored `.local-showcase/lantern_court/`. The runtime GLB embeds its texture images; it contains no external models, stock images or borrowed architectural design.
