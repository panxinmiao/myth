# Prism Folio

An original optical study for Myth Engine: three folded glass pages rise from a graphite spine in front of a patterned stage. Clear, violet and amber glass show transmission, volume absorption, roughness and dispersion through a small set of scene controls.

![Prism Folio rendered by Myth](preview.jpg)

Prism Folio is an independent viewer in the [showcase package](../../README.md), alongside the [character portrait](../portrait/README.md) and [Myth Orrery](../myth_orrery/README.md). It keeps its complete opaque stage so the patterned background remains available for screen-space refraction.

## Run and explore

From the repository root:

```powershell
cargo run -p showcase --bin prism_folio --release
```

The web controls switch **Day / Dusk**, select a page pose, select **Look closer / Overview**, pause motion and reset the view. Expand **Inside the glass** to compare dispersion on and off. The viewer respects the browser's reduced-motion preference. Drag to orbit and scroll or pinch to zoom. Orbit spans approximately ±69° horizontally and 1–83° above the stage, with stable stops at the viewing limits.

| Key | Action |
| --- | --- |
| 1 / 2 | Day / Dusk lighting. |
| Space | Pause or resume the 10-second motion loop. |
| F | Select the next page pose; also works while paused. |
| D | Toggle dispersion. |
| V | Switch between detail and overview. |
| R | Reset the camera, keeping the light and material settings. |

This is a real-time glass scene. Refraction samples the visible opaque scene; it does not model projected caustics, offscreen geometry or multiple bounces through overlapping glass. The default and detail views place the patterned stage behind the glass; wider orbit angles expose these screen-space limitations.

## Build for the web

With the repository's WebAssembly prerequisites installed:

```powershell
cargo xtask build-app prism_folio --release
python -m http.server 8767 --bind 127.0.0.1 --directory dist
```

Open [the local viewer](http://127.0.0.1:8767/gallery/prism_folio/) in a WebGPU-capable browser. Serve the complete `dist` directory so the shared `gallery/assets` paths resolve. The regular full gallery build discovers this application through its Cargo metadata.

## Capture

The interactive viewer and [capture adapter](capture.rs) share the [scene configuration](rig.rs). Render an opaque frame with Myth:

```powershell
cargo run --release --example hero_capture -- `
    --scene prism_folio --preset day --opaque --size 1024 `
    --frames 1 --time 1.5 --output target/prism_folio_qa
```

The output contains `frame_0000.png` and a `capture.json` manifest. Use `--preset dusk` for the alternate light. Capture a complete loop with `--frames 0`, or use the common media script with Rust and FFmpeg installed:

```powershell
.\scripts\build-hero-video.ps1 -Scene prism_folio -Preset day -Opaque -Size 1024
```

This produces `loop.webm`, `poster.png` and `cover.jpg` under `target/showcase-media/prism_folio`. It leaves the current documentation homepage media in place. See the [shared media workflow](../../../../scripts/README-showcase-media.md) for options and manifest validation. Captures from before the adapter and rig moved into this package need fresh rendering before `-SkipRender` can reuse them.

## Assets and authoring

Runtime assets and provenance live in the [asset directory](../../../../examples/assets/prism_folio/README.md). The sculpture and patterned stage are original assets created for this scene. Editable Blender projects, procedural authoring scripts and intermediate renders are maintained locally under `.local-showcase/prism_folio`, outside Git and outside the gallery's runtime asset directory. A fresh checkout runs and captures the scene using the exported runtime assets; Blender is needed only when changing the authored geometry.
