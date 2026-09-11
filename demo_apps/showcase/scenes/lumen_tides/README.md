# Lumen Tides / 光潮穹廊

A river of warm light crosses a lifted nacre bridge beneath nine twisting
porcelain ribs. Cool light marks the vault; a fractured bronze sun closes the
nave. The architecture was built in Blender for this scene.

Lumen Tides belongs to the existing `showcase` package and has its own binary,
gallery entry and WASM module. It adds no workspace member.

```powershell
cargo run -p showcase --bin lumen_tides --release
cargo xtask build-app lumen_tides --release
```

Open `/gallery/lumen_tides/`, or select **Lumen Tides** in the gallery.

## Interactions

- **Tide / Afterglow** changes the field's colour and architectural fill light.
- **Pause** freezes both light positions and their visible motes.
- **The nave / The current / The crown** selects three camera docks.
- **Local lights** removes the GPU light contribution while retaining the motes,
  fixed architectural fill and material values.
- **Bloom** isolates the optical glow from direct illumination.
- **Reset view** returns to the first camera. Keyboard: `1`/`2`, `Space`, `V`,
  `L`, `B`, `R`, respectively.

The page supports reduced motion, touch input and bounded asset loading with a
retry state. Mobile user agents and compact views select a distributed 512-light
version (aspect below 0.75 or render short edge below 640 px); regular desktop
views use 2,048. Resizing updates this quality tier. The count describes the
generated field, including when its local illumination is switched off.

## Rendering

`field.wgsl` is shared verbatim between a compute producer and the visible-mote
vertex shader. The CPU uploads a small time/preset/count uniform, not thousands
of updated scene nodes. The compute pass writes the GPU local-light track;
Myth performs view-space conversion and clustered culling before PBR shading.
The visible motes form one merged octahedron mesh with per-vertex light IDs.

The scene explicitly selects `ClusteredShadingMode::ForceOn`: the default Auto
decision uses the CPU light count before GPU injection. Frame feature resolution
honours this setting even when the CPU local-light list is empty, enabling both
the clustered shader variant and the cluster passes for the later GPU track.
All local lights have finite positive ranges. Camera depth bounds are fitted
to the complete scene after orbit updates,
keeping the GPU field inside the range without wasting most logarithmic slices
on empty space in front of the architecture.

One CPU directional light provides architectural shadows. The thousands of GPU
point lights have no individual shadow maps. This scene does not rely on
volumetric fog, baked illumination, or emissive materials producing GI.

An absolute 12-second clock drives motion and colour pulses, shared by the app
and capture adapter. Both geometry bounds and the animated field cover the
complete trajectory, so pausing or capturing does not depend on wall-clock time.

## Capture and authoring

```powershell
cargo run --release --example hero_capture --features gltf-meshopt -- --scene lumen_tides --preset tide --frames 1 --width 1280 --height 720 --time 3 --opaque --output target/lumen-tides-still
.\scripts\build-hero-video.ps1 -Scene lumen_tides -Preset tide -Opaque -PosterTime 3
```

The capture adapter also accepts `afterglow`, `tide_unlit` and `tide_no_bloom` for
fixed-camera comparisons. It supplies a render callback to the shared capture
driver so the same GPU injection runs during screenshots and video generation.
Existing capture adapters retain the engine's standard rendering path.

Runtime geometry and provenance live in `examples/assets/lumen_tides/`.
The editable `.blend`, construction scripts and intermediate Blender studies
remain local in Git-ignored `.local-showcase/lumen_tides/`. Runtime geometry is
original and CC0-1.0; final showcase covers are rendered with Myth Engine.
