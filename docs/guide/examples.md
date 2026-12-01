---
description: Run Myth’s portrait, glass, lighting, Gaussian and terrain scenes, or recreate the Aperture Study cover in Python.
---

# Run the examples

[WebGPU gallery](/gallery/). Run native examples from the Myth 0.4 checkout with Rust 1.92 or newer.

## Aperture Study {#aperture-study}

![Curved metal vanes illuminated by warm and cool rectangular lights](/images/aperture-study-macro.webp)

Use Python 3.10 or newer. The `cover` and `macro` views export PNGs at 2400 × 1000 and 1920 × 1080 respectively.

```sh
python -m pip install ./bindings/python
python bindings/python/examples/aperture_study.py --view cover --output aperture-cover.png
python bindings/python/examples/aperture_study.py --view macro --output aperture-detail.png
```

[Python bindings](./python.md) · [Rectangular area lights](../advanced/area-lights.md)

## Cute Girl {#cute-girl}

[Open the character showcase](/gallery/?example=showcase). Switch between **Cinematic**, **Studio** and **Daylight** to see how the same animated face responds to different lights and HDR environments. Look at the soft transition from light to shadow across the cheeks and the sharper highlights along the hair.

```sh
cargo run --locked --release -p showcase --bin showcase
```

The coastal portrait is a Myth render of [CuteGirl G1 by tcube](https://sketchfab.com/3d-models/cutegirl-g1-4420eff446f047d89705091803bf3e8b) from the 0.3.0 README, cropped and re-encoded for the site. The model and portrait use [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The HDRI is [Blouberg Sunrise 2 by Greg Zaal, Poly Haven (CC0)](https://polyhaven.com/a/blouberg_sunrise_2).

## Prism Folio {#prism-folio}

[Open Prism Folio](/gallery/?example=prism_folio). Follow a line on the backdrop through the three glass pages as you orbit. In the native viewer, press **F** to change the fold and **D** to toggle dispersion on the amber page. The web controls offer the same comparison under **Inside the glass**.

```sh
cargo run --locked --release -p showcase --bin prism_folio
```

## Lumen Tides {#lumen-tides}

A GPU compute pass drives 2,048 local lights on desktop and 512 in compact views.

[Open Lumen Tides in the gallery](/gallery/?example=lumen_tides)

```sh
cargo run --locked --release -p showcase --bin lumen_tides
```

For the homepage view, select **Tide** (**1**) and **The current** (**V**), with bloom enabled. The frame is at 4.75 seconds. **Space** pauses the 12-second loop. **L** switches local lighting on and off.

The architecture and materials use CC0-1.0. The studio HDR uses MIT or Apache-2.0.

## Bistro Night {#bistro-night}

Prepare the model and environment as described in `examples/assets/bistro/README.md`.

```bash
cargo run -p showcase --bin bistro --release
```

Hold the right mouse button to look around, use WASD to move, and press **1** or **2** to switch lighting.

Capture the café corner with lighting preset 1.

```sh
cargo run --locked --release -p showcase --bin bistro -- --headless --width 2160 --height 1092 --eye "-18.65,3.22,2.15" --target "-4.2,4.34,-9.3" --fov 49 --lighting 1 --aa fxaa --warmup-frames 48 --timeout 120 --capture target/bistro-corner.png
```

Myth’s night scene uses a converted exterior model and custom lights. The original Amazon Lumberyard Bistro (2017) was created by Amazon Lumberyard and distributed by NVIDIA ORCA. [Source asset](https://developer.nvidia.com/bistro) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Memory Grove {#memory-grove}

[Open Memory Grove in the gallery](/gallery/?example=memory_grove)

```bash
cargo run -p showcase --bin memory_grove --release --features 3dgs
```

**A** replays the canopy reveal, **L** moves the key light and **P** switches between points and leaves. [Gaussian integration](../advanced/3dgs-integration.md)

## Cedar Crossing {#cedar-crossing}

Run with a prepared terrain cache or open an exported scene.

```bash
cargo run --release --example terrain_showcase --features terrain -- --assets .local-showcase/terrain-assets
```

[Asset setup, controls and export (Chinese)](../zh/guide/terrain-showcase.md) · [Terrain system](../architecture/terrain-system.md)
