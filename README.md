# Myth Engine

**A real-time 3D rendering engine for native apps and WebGPU-enabled browsers, built with Rust and wgpu.**

Myth supports glTF animation and PBR materials, and can render inside a host application or offscreen.

[What's new in 0.4](https://panxinmiao.github.io/myth/guide/whats-new-0.4) · [Documentation](https://panxinmiao.github.io/myth/) · [WebGPU gallery](https://panxinmiao.github.io/myth/gallery/) · [Rust examples](examples/) · [简体中文](README_zh.md)

[![Coastal light catches the cheek and dark hair of the Cute Girl portrait](docs/public/images/cute-girl-coast.webp)](https://panxinmiao.github.io/myth/gallery/?example=showcase)

[Open the portrait](https://panxinmiao.github.io/myth/gallery/?example=showcase) to compare skin shading under three lighting presets. Myth render of [CuteGirl G1 by tcube](https://sketchfab.com/3d-models/cutegirl-g1-4420eff446f047d89705091803bf3e8b) · [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) · [HDRI by Greg Zaal, Poly Haven](https://polyhaven.com/a/blouberg_sunrise_2).

## Run the 0.4 release candidate

This checkout targets **`0.4.0-rc.1`** and requires **Rust 1.92+**. From the repository root, render a textured triangle in a native window.

```sh
cargo run --locked --release --example hello_triangle
```

To explore the editor preview, run `cargo run --locked --release -p myth_editor`. To start your own Rust application, follow the [quick start](docs/guide/quick-start.md). For an existing 0.3 project, use the [upgrade guide](docs/guide/upgrade-0.4.md).

## Scenes rendered with Myth

| [Aperture Study · area lights on metal](bindings/python/examples/aperture_study.py) | [Prism Folio · glass refraction](https://panxinmiao.github.io/myth/gallery/?example=prism_folio) |
| --- | --- |
| ![Blue and copper highlights trace three rows of curved metal vanes](docs/public/images/aperture-study-macro.webp) | ![Three glass pages bend the lines of a patterned backdrop](docs/public/images/prism-folio-glass.webp) |

| [Lumen Tides](demo_apps/showcase/scenes/lumen_tides/) | [Bistro Night](demo_apps/showcase/scenes/bistro/) |
| --- | --- |
| ![Turquoise light crosses porcelain arches above a winding bridge](docs/public/images/lumen-tides-current.webp) | ![A blue scooter outside a café lit by shop windows and overhead string lights](docs/public/images/bistro-corner.webp) |

| [Memory Grove](demo_apps/showcase/scenes/memory_grove/) | [Cedar Crossing](examples/terrain_showcase.rs) |
| --- | --- |
| ![A teal Gaussian canopy over a sculpted mesh trunk](docs/public/images/showcase-memory-grove.webp) | ![A stone bridge over the river in a wooded valley](docs/public/images/showcase-cedar-crossing.webp) |

[Run the examples](https://panxinmiao.github.io/myth/guide/examples)

Bistro uses Amazon Lumberyard Bistro (2017), distributed by NVIDIA ORCA. [Credits and CC BY 4.0 license](examples/assets/bistro/ATTRIBUTION.md)

## What changed in 0.4

- **Multiple views of one scene.** Publish scene changes once, then give each view its own camera, output and temporal history. The render graph eliminates unused passes before preparing their resources. [Render graph](docs/architecture/render-graph.md) · [Render views (Chinese)](docs/render-views.md)
- **Editable projects.** Import a model, adjust materials and keyframe a camera in the native editor preview. Enable `scene-io` to load the saved scene in your application. [Editor manual (Chinese)](docs/zh/editor/index.md) · [Scene IO](docs/guide/scene-io.md)
- **Paged terrain.** Cook a heightfield, stream its levels of detail and query the ground for gameplay. The native `terrain` preview also supports layered PBR materials, vegetation, roads and water. [Terrain system](docs/architecture/terrain-system.md)
- **Gaussian splats alongside meshes.** Enable the experimental `3dgs` renderer to draw both in the same view. Packed MGS assets support HTTP range streaming. Meshes and splats can cast shadows on each other with opt-in Gaussian lighting and shadows. [3DGS integration](docs/advanced/3dgs-integration.md)

MGS, Gaussian Package and Myth Collision Stream are pre-release formats. Use the [Myth Gaussian Toolchain](https://panxinmiao.github.io/myth-gaussian-toolchain/) to author and validate assets. Additional rendering, API and asset changes are in the [changelog](CHANGELOG.md).

## Use Myth in your project

| Workflow | Entry point |
| --- | --- |
| Rust with the published 0.3.0 crate | Run `cargo add myth-engine@=0.3.0`, then import `myth`. [0.3.0 examples](https://github.com/panxinmiao/myth/tree/0.3.0/examples) · [0.3.0 API](https://docs.rs/myth-engine/0.3.0/myth/index.html) · [Release](https://github.com/panxinmiao/myth/releases/tag/0.3.0) |
| Custom rendering | Choose a render path, write a WGSL material, or insert a pass into the frame. [Render paths](docs/architecture/rendering-pipeline.md) · [Custom shaders](docs/advanced/custom-shader.md) |
| Python and offscreen capture | Build a scene in Python and read back the rendered image. [Python bindings](bindings/python/) · [Python guide](docs/guide/python.md) |

## License

Myth Engine is dual-licensed under [MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE), at your option.
