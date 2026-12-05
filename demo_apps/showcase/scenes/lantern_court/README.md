# Lantern Court / 灯火阶庭

An original architectural showcase for Myth Engine: a vermilion portico, two basalt archive walls and a folded bronze-railed stair connecting three levels. The lantern room completes the skyline. Geometry and embedded basalt roughness/normal textures are original Blender work.

![Lantern Court rendered by Myth](preview.jpg)

```powershell
cargo run -p showcase --bin lantern_court --release
cargo xtask build-app lantern_court --release
```

The web controls switch **Night / Dawn**, replay **Follow the light**, visit **The court / The threshold / The lantern**, pause the guide and reset the view. Open **Where the light falls** to toggle only the courtyard wall lamps. Drag to orbit; scroll or pinch to zoom. Keyboard: `1`/`2` lighting, `G` guide, `Space` pause, `V` next dock, `L` courtyard lamps, `R` reset.

The default composition is already illuminated. Guide is a single ascent that settles at six seconds; it does not replay indefinitely. Pausing freezes its actual light intensities and diffuser material state. Reduced motion starts paused. The camera remains under user control, with three fixed docks and internal OrbitControls limits; no camera path overrides a drag. Loading failures expose a retry link, with a bounded 90-second startup timeout.

The desktop rig uses **28 finite-range local lights** across the stairs, roof, entrance and courtyard walls. Night enables a shadow-casting roof spotlight and entrance point light. Dawn uses one shadow-casting sun. The mobile tier uses ten local lights, one shadow light and FXAA, with SSAO disabled.

Emissive diffusers mark each lamp. Dynamic lights at the corresponding Blender anchors illuminate nearby surfaces. The courtyard comparison switches the four wall fixtures only, or two in the mobile tier. Short ranges limit light bleed from fixtures without shadows.

The [shared rig](rig.rs) and [capture adapter](capture.rs) live beside this viewer in the [showcase package](../../README.md). Lantern Court keeps its own binary, WASM module and `/gallery/lantern_court/` URL. The adapter supplies a deterministic 12-second light sequence to the common media capture pipeline. It shares the original Myth Orrery studio HDR. At six seconds all fixtures are lit; the second half fades back to the opening state for a seamless capture loop.

```powershell
./scripts/build-hero-video.ps1 -Scene lantern_court -Preset night -PosterTime 6 -Opaque
```

The [shared media workflow](../../../../scripts/README-showcase-media.md) describes output paths and validation.

The exported scene GLB includes its textures. The [asset manifest](../../../../examples/assets/lantern_court/asset_manifest.json) records source and geometry details.
