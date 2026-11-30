# Bistro Night

A desktop night exterior using the complete Amazon Lumberyard Bistro geometry,
source-derived fixture positions, two saved lighting schemes and a reference-facing
camera. The large GLB and HDR environment are external runtime assets; they are not
included in Git or Git LFS. Install them before launching this viewer.

![Bistro night exterior rendered by Myth](preview.png)

## Install and run

Follow [the asset preparation instructions](../../../../examples/assets/bistro/README.md)
to install into the local `examples/assets/bistro/` directory, or prepare a package
under an external asset root. The model embeds its textures; a complete package also
contains `environment.hdr`, `scene_manifest.json` and `lighting/scheme-{1,2}.json`.
The repository retains the small configuration, conversion recipe and source notices.

```powershell
cargo run -p showcase --bin bistro --release
# External installation: E:/MythAssets/bistro contains the complete package.
cargo run -p showcase --bin bistro --release -- --assets E:/MythAssets
```

`--assets` selects the parent of the `bistro` directory, not the model file.
Run from the repository root when using the default relative path.
Native-resolution FXAA is the default. `--aa taa` enables the engine's existing TAA;
`--aa none` is available for comparison. The previous experimental moving-scene
wire proxies, texture atlas changes, spatial supersampling, coverage filters and
shader probes have been removed. Fine geometry can still flicker in motion; the
showcase does not claim that this problem has been solved.

Hold the right mouse button to look around. WASD moves, Space/Q rises/lowers,
Shift moves faster and Ctrl moves slower. R restores the reference camera;
plus/minus adjusts exposure; P prints the camera; F12 saves a PNG and metadata
under `target/bistro-captures/`; Escape closes the viewer. Free flight is
unconstrained by geometry.

## Saved lighting schemes

![Scheme 1 (left) and scheme 2 (right), with the same camera and FXAA](preview-lighting-schemes.jpg)

Startup selects scheme 1, the original night lighting. Click the bottom-left
selector or press 1/2 to switch. H toggles the panel. Switching keeps the camera
and AA mode, restores absolute material/light values and invalidates TAA history.
The panel owns its input while active, so clicking it does not move the camera.

Scheme 2 is an image-based lighting study of the supplied Filament reference:
darker upper facades, less colored spill, localized street illumination and warm
haze beyond the foreground. It is not a reconstruction of Filament's original
renderer settings. The initial camera is reconstructed from image landmarks;
`scene_manifest.json` also preserves the original source camera.

```powershell
cargo run -p showcase --bin bistro --release -- --lighting 2
```

The presets live in `examples/assets/bistro/lighting/scheme-1.json` and
`scheme-2.json`. `--lighting-dir PATH` selects another directory with those two
filenames. Each preset includes absolute light intensities, shadows, environment,
sky, tone mapping, screen-space effects, bloom, haze and emissive material values.
CLI lighting overrides affect both in-memory schemes without rewriting files.
`--light-scale 0.5` is the original calibration. The +/- exposure adjustment is
temporary and switching schemes restores the selected preset's exposure.

## Native capture and comparisons

```powershell
cargo run -p showcase --bin bistro --release -- --width 1280 --height 816 --capture target/bistro-captures/native.png --exit-after-capture
```

The native application waits for the full model, dependent textures and published
environment, warms 48 frames, then asynchronously reads a successfully submitted
final-LDR frame. The PNG excludes the UI overlay. Adjacent JSON records the actual
physical image dimensions, camera, selected lighting and submitted frame. Loading
or readback failure, timeout, or closing before completion causes failure.

The same scene can render offscreen for iteration:

```powershell
cargo run -p showcase --bin bistro --release -- --headless --width 960 --height 612 --capture target/bistro-captures/iteration.png
```

Offscreen metadata is labeled `headless-final-ldr`; native-window captures use
`native-window-final-ldr`. A capture is rendering evidence, not a runtime FPS result.
For a render comparison between revisions, keep the external asset checksums,
GPU backend, resolution, camera, lighting preset and effect switches identical.
Compare native-window and headless captures separately. Keep FXAA and TAA as
separate test cases because the latter updates temporal history. The 48-frame
warmup and capture time include work done to produce the comparison images.
For a deterministic moving-camera sequence, use:

```powershell
cargo run -p showcase --bin bistro --release -- --motion-test --motion-start 16 --motion-frames 48 --motion-offset 0.25,0,0 --capture-frames 96 --capture-step 1 --capture target/bistro-captures/motion/frame.png --exit-after-capture
```

`--lighting-switch-test` alternates schemes every 32 capture frames. It requires
scheme 1 and cannot be combined with `--light-step-test`. The light-step mode
disables fixture lights on frames 16-47 and then restores them. These modes remain
available for repeatable checks, without enabling an experimental rendering path.

Use `--help` for all options. The viewer retains camera and lighting controls
(`--eye`, `--target`, `--fov`, `--exposure`, `--environment-intensity`,
`--light-scale`, `--moon-intensity`, `--fog-density`, `--fog-ground`), effect toggles
(`--no-ssao`, `--no-ssr`, optional `--ssgi`) and `--bloom-strength`.
Explicit TAA uses feedback 0.95 and sharpening 0.5, configurable through
`--taa-feedback` and `--taa-sharpen`. Static TAA convergence does not establish
moving-scene stability. Historical captures remain local under
`target/bistro-captures/`; they describe their recorded builds, not this cleanup.

## Rendering and asset scope

The scene uses point/spot fixtures, moon light, physical materials, HDR environment
lighting, FXAA, SSAO, SSR, bloom and a scene-owned height-haze pass. SSGI is optional
and disabled in the reference preset. The haze is a bounded single-scattering
approximation without volumetric shadows. Scene geometry and source textures are
preserved; this is a raster night adaptation, not a claim of renderer parity.

Amazon Lumberyard Bistro is an ORCA asset from Amazon Lumberyard (2017), under
CC BY 4.0. The recipe converts the exterior to glTF, resizes textures and the
HDR environment, and authors the night camera and lighting. Source links,
notices, hashes and conversion policies remain in
[examples/assets/bistro](../../../../examples/assets/bistro/README.md).
