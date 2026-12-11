---
description: Run Myth’s Rust examples and WebGPU showcases, inspect a Gaussian asset, or render the Aperture Study cover in Python.
---

# Run the examples

Run the commands from the Myth 0.4 source root with Rust 1.92 or newer. To try the interactive scenes in a WebGPU browser, open the [online gallery](/gallery/).

## Start with a cube {#start-with-a-cube}

Open a window with a rotating cube, or render a checkerboard cube into an 800 × 600 `output.png` with a headless GPU. Both examples create their scene assets in code.

```sh
cargo run --locked --example rotating_cube
cargo run --locked --example headless_export --no-default-features
```

[Quick start](./quick-start.md) · [Headless rendering](../advanced/headless-rendering.md)

## Lightborne {#lightborne}

Run `cargo run --locked --release -p studies -- lantern` from this checkout. Pause with Space and drag to compare lanterns with distant ridges. Use Left and Right to adjust nightfall, Up and Down to zoom, and R to reset. Substitute `umbra`, `meridian` or `filament` for `lantern` to change scenes.

[Lantern Drift](/gallery/?example=lantern) · [Umbra](/gallery/?example=umbra) · [Meridian](/gallery/?example=meridian) · [Filament](/gallery/?example=filament)

The two standalone examples below isolate layered parallax and tube deformation. Pause and drag horizontally in the first, then orbit and zoom in the second.

```sh
cargo run --locked --release --example lantern_drift
cargo run --locked --release --example filament_tubes
```

## Aperture Study {#aperture-study}

![Aperture Study, a blue and copper spiral rendered with Myth’s Python bindings.](/images/aperture-study-cover.webp)

Use Python 3.10 or newer and a GPU for offscreen rendering. Installing from the checkout builds the bindings from source. The `cover` and `macro` views export PNGs at 2400 × 1000 and 1920 × 1080 respectively.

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

The showcase uses [CuteGirl G1 by tcube](https://sketchfab.com/3d-models/cutegirl-g1-4420eff446f047d89705091803bf3e8b), licensed under [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The HDRI is [Blouberg Sunrise 2 by Greg Zaal, Poly Haven (CC0)](https://polyhaven.com/a/blouberg_sunrise_2).

## Myth Orrery {#myth-orrery}

Orbit the mechanical sculpture and compare its porcelain and brass under three lighting presets. Press **1**, **2** or **3** to change the light and **Space** to pause or resume the animation. [Open Myth Orrery](/gallery/?example=myth_orrery)

```sh
cargo run --locked --release -p showcase --bin myth_orrery
```

## Prism Folio {#prism-folio}

[Open Prism Folio](/gallery/?example=prism_folio). Follow a line on the backdrop through the three glass pages as you orbit. In the native viewer, press **F** to change the fold and **D** to toggle dispersion on the amber page. The web controls offer the same comparison under **Inside the glass**.

```sh
cargo run --locked --release -p showcase --bin prism_folio
```

## Lantern Court {#lantern-court}

Explore how local lights illuminate the courtyard and stairway at night and dawn. Press **1** or **2** to switch lighting, **G** to start the light guide and **L** to toggle the courtyard wall lamps. [Open Lantern Court](/gallery/?example=lantern_court)

```sh
cargo run --locked --release -p showcase --bin lantern_court
```

## Lumen Tides {#lumen-tides}

A GPU compute pass drives 2,048 local lights on desktop and 512 in compact views.

[Open Lumen Tides in the gallery](/gallery/?example=lumen_tides)

```sh
cargo run --locked --release -p showcase --bin lumen_tides
```

To compare local lighting, select **Tide** (**1**) and **The current** (**V**), with bloom enabled. Press **Space** at 4.75 seconds to pause the 12-second loop. **L** switches local lighting on and off.

The architecture and materials use CC0-1.0. The studio HDR uses MIT or Apache-2.0.

## Bistro Night {#bistro-night}

This desktop viewer needs the exterior model and HDR environment. Save the [Bistro v5.2 source archive](https://developer.nvidia.com/bistro) at `.local-showcase/bistro/Bistro_v5_2.zip`, then run the preparation script with Blender 5.2.1 LTS on `PATH` and Pillow and NumPy installed in Python.

```sh
python scripts/prepare-bistro-assets.py --blender blender
```

The script installs the assets in `examples/assets/bistro`. For external packages and other options, see `examples/assets/bistro/README.md` in the checkout.

```sh
cargo run --locked --release -p showcase --bin bistro
```

Hold the right mouse button to look around, use WASD to move, and press **1** or **2** to switch lighting.

Capture the café corner with lighting preset 1.

```sh
cargo run --locked --release -p showcase --bin bistro -- --headless --width 2160 --height 1092 --eye "-18.65,3.22,2.15" --target "-4.2,4.34,-9.3" --fov 49 --lighting 1 --aa fxaa --warmup-frames 48 --timeout 120 --capture target/bistro-corner.png
```

Myth’s night scene uses a converted exterior model and custom lights. The original Amazon Lumberyard Bistro (2017) was created by Amazon Lumberyard and distributed by NVIDIA ORCA. [Source asset](https://developer.nvidia.com/bistro) · [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)

## Memory Grove {#memory-grove}

[Open Memory Grove in the gallery](/gallery/?example=memory_grove)

```sh
cargo run --locked --release -p showcase --bin memory_grove --features 3dgs
```

**A** replays the canopy reveal, **L** moves the key light and **P** switches between points and leaves. [Gaussian integration](../advanced/3dgs-integration.md)

## Gaussian asset viewer {#gaussian-viewer}

Use this example to open a Gaussian asset or streaming scene you already have. `3dgs-full` enables the format features required by the viewer. [Supported inputs and navigation](../advanced/3dgs-viewer-navigation.md)

```sh
cargo run --locked --release --example gaussian_splatting_viewer --features 3dgs-full
```

## Cedar Crossing {#cedar-crossing}

Prepare a terrain asset cache, then launch the native terrain example. [Asset setup, controls and export (Chinese)](../zh/guide/terrain-showcase.md)

```sh
cargo run --locked --release --example terrain_showcase --features terrain -- --assets .local-showcase/terrain-assets
```

To open an exported map, enable `scene-io` and point `--map` at the `.mythscene` file within its complete map directory.

```sh
cargo run --locked --release --example terrain_showcase --features terrain,scene-io -- --map .local-showcase/maps/CedarCrossing/CedarCrossing.mythscene
```

[Terrain system](../architecture/terrain-system.md)
