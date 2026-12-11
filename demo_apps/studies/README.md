# Lightborne · 千灯

[中文说明](README_zh.md)

The four scenes in this gallery share one Rust executable and one WebGPU module. Each scene starts with an empty asset store. It builds its geometry, materials and lights in code.

[![Lantern Drift](images/lantern.webp)](src/lantern.wgsl)

| Scene | Control | Implementation |
| --- | --- | --- |
| `lantern` · Lantern Drift | Dusk to night | [River valley, paper lanterns and parallax](src/lantern.wgsl) |
| `umbra` · Umbra | Partial to annular eclipse | [Analytic wave normals and filtered reflections](src/umbra.wgsl) |
| `meridian` · Meridian | Morning to midday | [Distance fields, shadows and reflections](src/meridian.wgsl) |
| `filament` · Filament | Tight to open weave | [Indexed tube geometry](src/filament.rs) and [vertex deformation](src/filament/weave.wgsl) |

## Desktop

Run from the engine repository root. A GPU is required, including for offscreen capture.

```sh
cargo run --locked --release -p studies -- lantern
```

Drag the left mouse button to change the view. Left and Right adjust the scene control. Up and Down or the wheel change zoom. Space pauses the animation while the other controls remain active. R returns to the starting view.

To inspect one technique at a time, compare [Lantern Parallax](../../examples/lantern_drift.rs) and [Filament Tubes](../../examples/filament_tubes.rs). The first shades a single plane. The second builds a tubular mesh and uses the vertex shader to weave it into a knot.

## Record a loop

```sh
cargo run --locked --release -p studies -- lantern --capture target/lantern 360 0.72
ffmpeg -framerate 30 -i target/lantern/%04d.png -frames:v 360 -c:v libx264 -crf 16 -pix_fmt yuv420p -movflags +faststart target/lantern.mp4
```

The recorder writes 1920 × 1080 PNGs numbered from zero. Use a separate output folder for each take. Existing numbered images in that folder are overwritten. Omit the frame count for a single frame. The optional last argument sets the control in the range 0–1. Each cycle takes 360 frames at 30 fps. The film used additional camera moves and a higher-resolution Python variant of Filament.

## WebGPU

Install the `wasm32-unknown-unknown` target, Clang and the [matching wasm-bindgen CLI](../../xtask/README.md). To update just this app in an existing Gallery, run `cargo xtask build-app studies --release`. To regenerate the manifest and build a focused preview, run the commands below. The Gallery builder replaces `dist/gallery/` with the selected entries. Omit `--only studies` for a full Gallery.

```sh
cargo xtask build-gallery --release --only studies
python -m http.server 8000 --bind 127.0.0.1 --directory dist
```

Open [Gallery](http://127.0.0.1:8000/gallery/?example=lantern) or the [standalone player](http://127.0.0.1:8000/gallery/studies/?scene=lantern). Replace `lantern` with another scene key from the table. The controls stay available in a paused frame. Browsers requesting reduced motion start paused.

The three full-screen studies use the same vertex layout and camera uniforms. Filament uses a perspective camera and 72 tubes plus a reflected copy. [The player](src/main.rs) applies a common view state for native, capture and WebGPU. [Gallery entries](Cargo.toml) pass the scene key in the URL. The app needs no shared model downloads.
