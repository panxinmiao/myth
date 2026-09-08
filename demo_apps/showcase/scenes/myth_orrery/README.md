# Myth Orrery Showcase

Myth Engine's original hero scene combines porcelain, brass, enamel and a luminous blue core in an animated mechanical artifact. The interactive viewer and homepage captures share [one camera, lighting and post-processing configuration](rig.rs), with Cinematic, Studio and Daylight presets.

The [asset directory](../../../../examples/assets/myth_orrery/README.md) contains the runtime GLB, original HDR and asset metadata. The editable Blender project and generation script are retained locally outside Git. Every model component and environment is authored for this scene; no third-party model downloads are needed.

The original [character showcase](../portrait/README.md) remains available as a separate viewer. Both belong to the [showcase package](../../README.md), with independent binaries and WASM modules. Both entries are included by the regular full gallery build; this scene supplies the documentation homepage hero.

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

The application is written to `dist/gallery/myth_orrery`. Open [the local showcase](http://127.0.0.1:8767/gallery/myth_orrery/) in a WebGPU-capable browser. Serve the whole `dist` directory so the shared `dist/gallery/assets` URLs resolve. These commands create and serve a local build; they do not publish a deployment.

## Capture and homepage media

The [scene capture adapter](capture.rs) reuses the viewer's rig. Render one opaque frame through the shared capture command:

```powershell
cargo run --release --example hero_capture -- `
    --scene myth_orrery --size 1024 --frames 1 --opaque --time 1.5 --output target/orrery_qa
```

`frame_0000.png` and a `capture.json` provenance manifest are written to the output directory. `--frames 0 --fps 30` captures the complete 360-frame loop. Use `--transparent`, `--preset studio`, `--preset daylight` or `--width` / `--height` as needed. The `hero_capture` example name and `HERO_*` environment variables remain supported; its default scene is `myth_orrery`.

Generate a scene-specific media bundle with Rust and FFmpeg installed:

```powershell
.\scripts\build-hero-video.ps1 -Scene myth_orrery -Size 1024 -PosterTime 1.5
```

This writes `loop.webm`, `poster.png` and `cover.jpg` under `target/showcase-media/myth_orrery`. Add `-Opaque` to keep the stage background in the video and poster. To explicitly replace the documentation homepage media:

```powershell
.\scripts\build-hero-video.ps1 -Scene myth_orrery -Homepage -Size 1024 -PosterTime 1.5
```

Only `-Homepage` selects `docs/public/media/demo.webm`, `docs/public/images/hero.png` and `docs/public/images/hero.jpg`. `-SkipRender` validates both animation and cover manifests, including source/asset hashes and requested settings, before encoding. Captures from before the scene-package move or without current provenance must be rendered again. See the [shared media workflow](../../../../scripts/README-showcase-media.md) for output paths and adding another scene adapter. All these images are rendered by Myth; Blender authoring files are maintained separately on the local machine.
