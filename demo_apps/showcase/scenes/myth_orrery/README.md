# Myth Orrery Showcase

Myth Engine's original hero scene combines porcelain, brass, enamel and a luminous blue core in an animated mechanical artifact. The interactive viewer and homepage captures share [one camera, lighting and post-processing configuration](rig.rs), with Cinematic, Studio and Daylight presets.

The [asset directory](../../../../examples/assets/myth_orrery/README.md) contains the exported GLB, original HDR and asset metadata. The model and environment were created for this scene.

The [showcase package](../../README.md) includes both Myth Orrery and the [character showcase](../portrait/README.md), each with its own binary and WASM module.

## Run locally

From the repository root:

```powershell
cargo run -p showcase --bin myth_orrery --release
```

| Input | Action |
| --- | --- |
| Mouse drag / wheel | Orbit / zoom; right drag pans. |
| Space | Pause or resume the artifact's 12-second animation. |
| R | Reset the camera. |
| 1 / 2 / 3 | Cinematic / Studio / Daylight lighting. |

The web overlay also provides preset, motion and reset controls. It respects the browser's reduced-motion preference. Narrow viewports preserve the artifact's width by adjusting the camera field of view.

## Build the web viewer

Install the repository's WebAssembly build prerequisites, then run:

```powershell
cargo xtask build-app myth_orrery --release
python -m http.server 8767 --bind 127.0.0.1 --directory dist
```

The application is written to `dist/gallery/myth_orrery`. Open [the local showcase](http://127.0.0.1:8767/gallery/myth_orrery/) in a WebGPU-capable browser. Serve the whole `dist` directory so the shared `dist/gallery/assets` URLs resolve.

## Capture scene media

The [scene capture adapter](capture.rs) reuses the viewer's rig. Render one opaque frame through the shared capture command:

```powershell
cargo run --release --example hero_capture -- `
    --scene myth_orrery --size 1024 --frames 1 --opaque --time 1.5 --output target/orrery-still
```

`frame_0000.png` and a `capture.json` provenance manifest are written to the output directory. `--frames 0 --fps 30` captures the complete 360-frame loop. Use `--transparent`, `--preset studio`, `--preset daylight` or `--width` / `--height` as needed. The `hero_capture` example name and `HERO_*` environment variables remain supported; its default scene is `myth_orrery`.

Generate a scene-specific media bundle with Rust and FFmpeg installed:

```powershell
.\scripts\build-hero-video.ps1 -Scene myth_orrery -Size 1024 -PosterTime 1.5
```

This writes `loop.webm`, `poster.png` and `cover.jpg` under `target/showcase-media/myth_orrery`. Add `-Opaque` to keep the stage background in the video and poster.

`-SkipRender` validates the animation and cover manifests against the requested settings, scene source and assets before encoding. See the [shared media workflow](../../../../scripts/README-showcase-media.md) for options and how to add a scene adapter.
