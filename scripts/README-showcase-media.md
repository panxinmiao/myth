# Showcase media capture

`build-hero-video.ps1` is the common render/encode entry point. Each supported scene owns `capture.rs` and `rig.rs` beside its viewer under `demo_apps/showcase/scenes/<scene>/`; camera, lighting and post-processing come from that shared rig. The [showcase collection](../demo_apps/showcase/README.md) uses one Cargo package with separate scene binaries and WASM modules. Blender authoring and asset generation are a separate local workflow.

## Generate a bundle

Run from the repository root with Rust and FFmpeg installed:

```powershell
.\scripts\build-hero-video.ps1 -Scene myth_orrery -Preset cinematic
```

The script captures one complete animation loop, a poster and an opaque cover. Defaults are 1024-square capture, 30 FPS, 768-square WebM/PNG, and a poster at 1.5 seconds. The JPEG retains the capture resolution. The poster time is snapped to a captured frame; the cover uses that exact sampled pose.

| Option | Purpose |
| --- | --- |
| `-Scene`, `-Preset` | Select a registered scene and its own lighting preset. `myth_orrery`: `cinematic`, `studio`, `daylight`; `prism_folio`: `day`, `dusk`; `lantern_court`: `night`, `dawn`; `memory_grove`: `canopy`; `lumen_tides`: `tide`, `afterglow`, `tide_unlit`, `tide_no_bloom`. Omitting the preset selects the first listed preset for that scene. |
| `-Opaque` | Keep the scene background in the video and PNG. Useful when glass or architecture needs its surroundings. The default uses alpha. |
| `-Size`, `-OutputSize`, `-Fps` | Set capture resolution, encoded WebM/PNG resolution and capture frame rate. |
| `-PosterTime` | Select a time inside the scene loop. |
| `-Warmup` | Number of GPU/history warmup frames; defaults to 16. |
| `-CaptureDirectory` | Override raw captures, normally `target/showcase-captures/<Scene>/{frames,cover}`. |
| `-OutputDirectory` | Override encoded bundle location, normally `target/showcase-media/<Scene>`. |
| `-Ffmpeg` | Executable name or full path when FFmpeg is absent from `PATH`. |
| `-SkipRender` | Re-encode matching existing captures. |

Prism Folio uses an opaque optical stage so the glass has a backdrop to refract:

```powershell
.\scripts\build-hero-video.ps1 -Scene prism_folio -Preset day -Opaque -PosterTime 1.5
```

Capture the architectural or hybrid Gaussian scene:

```powershell
.\scripts\build-hero-video.ps1 -Scene lantern_court -Opaque -PosterTime 6
.\scripts\build-hero-video.ps1 -Scene memory_grove -Opaque -PosterTime 6
.\scripts\build-hero-video.ps1 -Scene lumen_tides -Opaque -PosterTime 3
```

The script enables the `3dgs` Cargo feature automatically for Memory Grove. When invoking `hero_capture` directly, build or run it with `--features 3dgs`. Lumen Tides automatically enables `gltf-meshopt`; pass `--features gltf-meshopt` when invoking its capture directly. Other scenes do not require Gaussian support.

Use the same scene, preset, size, FPS, background, warmup and sampled poster time with `-SkipRender`. The encoder validates **both** `capture.json` manifests before replacing any outputs: schema, scene, settings, complete loop/frame inventory, and SHA-256 hashes of the capture code, adapter, shared rig and runtime assets. Changing only `-OutputSize` or the output destination does not require recapturing. Old manifests without this provenance are rejected. This check covers the listed capture inputs; after changes to engine internals, render fresh captures as well.

The scene-package consolidation moved adapters and rigs and changed the capture driver's source paths. Existing capture manifests therefore become stale even though scene IDs, output directories and runtime asset URLs are unchanged. Rerun the same command **without `-SkipRender`** to regenerate frames and provenance; do not rewrite old paths or hashes to reuse captures from before the move.

Transparent output uses VP9 WebM alpha with a PNG fallback for reduced motion and browsers without suitable alpha playback. Opaque mode keeps the same container and file naming. No HEVC alpha encoding or external service is required. The scripts do not recursively delete capture directories; a failed capture removes its success manifest so a later encode cannot silently use a partial render.

## Rebuild the website's Orrery

The homepage uses a 480-pixel transparent loop at 20 FPS. Its still image uses the first frame so that playback starts in the same pose.

```powershell
$bundle = 'target/orrery-home'
.\scripts\build-hero-video.ps1 -Scene myth_orrery -Preset cinematic -Size 768 -OutputSize 480 -Fps 20 -PosterTime 0 -CaptureDirectory target/orrery-home-capture -OutputDirectory $bundle
Copy-Item "$bundle/loop.webm" docs/public/media/myth-orrery.webm
ffmpeg -y -i "$bundle/poster.png" -frames:v 1 -c:v libwebp -compression_level 6 -quality 84 docs/public/images/myth-orrery.webp
```

## Add a scene adapter

1. Add `demo_apps/showcase/scenes/<scene>/capture.rs`, following [Myth Orrery's adapter](../demo_apps/showcase/scenes/myth_orrery/capture.rs). Reuse the adjacent `rig.rs` and list every additional source file under its current repository path in `SOURCE_FILES`; list runtime assets relative to `examples/assets/` in `ASSET_FILES`.
2. Implement `prepare`: load the assets with a bounded timeout, create the scene, apply its named preset/background, and pose it at the requested time. Animation-only adapters may return the finite positive loop duration. Procedural adapters return a `CaptureScene` containing that duration and an `update` callback which applies absolute sample time. The capture driver calls this callback before `Engine::update(dt)`; warmup holds the starting pose. A GPU-driven scene can additionally supply `render: Some(...)` to run the same RDG injection as its viewer; `None` retains standard engine rendering. Do not use wall-clock time or advance motion inside rendering.
3. Register the module and its source-input/prepare branches in [hero_capture.rs](../examples/hero_capture.rs). Update its help/available-scenes text and the script's default preset selection. Register the interactive binary and gallery entry in the [showcase package](../demo_apps/showcase/Cargo.toml), including any scene-specific feature requirement. No per-scene FFmpeg script is needed.
4. Verify a small capture and encode using that scene's preset and background; inspect the first frame and confirm `-SkipRender` accepts the unchanged bundle and rejects changed settings.

The compatibility command `cargo run --release --example hero_capture -- --scene myth_orrery ...` remains available for individual frames and non-square captures. `--help` describes its options; `HERO_SCENE` extends the existing `HERO_*` environment variable support. The original character showcase remains an independent viewer and does not currently register a headless capture adapter.
