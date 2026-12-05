---
title: What's new in Myth 0.4
description: Explore mesh and Gaussian lighting, streamed terrain, editable scenes and multi-camera rendering in the Myth 0.4 release candidate.
---

# What's new in Myth 0.4

This guide covers `0.4.0-rc.1`, the release candidate for Myth 0.4.0. Try the demos below from the candidate checkout, or start with the [upgrade guide](./upgrade-0.4) if you have a 0.3 project. The [candidate release notes](../articles/myth-0-4) cover implementation details and SSGI benchmark results.

## Light a Gaussian canopy and a mesh trunk together

Open Memory Grove and expand **Roots & leaves** to compare shadows cast by the mesh trunk and the Gaussian canopy. In your own app, enable the experimental `3dgs` feature and select lighting and shadow casting per instance. MGS and Streamed SOG stream visual detail. A Gaussian Package can pair an MGS visual with independently streamed MCS collision.

[Open Memory Grove in the gallery](/gallery/?example=memory_grove) · [Run locally](./examples#memory-grove) · [Gaussian streaming](../advanced/3dgs-streaming)

## Walk across a streamed valley

Cedar Crossing uses a 512 × 512 metre dataset. Press **Tab** to switch from flight to a third-person character that requests collision pages underfoot. The native terrain preview is opt-in through the `terrain` feature and uses an offline-cooked dataset.

[Run Cedar Crossing](./examples#cedar-crossing) · [Terrain architecture](../architecture/terrain-system)

## Take a scene from the editor into Rust

Launch the native editor preview from the candidate checkout with Rust 1.92 or newer.

```sh
cargo run --locked --release -p myth_editor
```

Import a model, edit its materials and save a `.mythscene`. Enable `scene-io` in your Rust app to load the document with its referenced assets. [Save and load a scene](./scene-io)

## Render one world from several cameras

A game camera and an offscreen view can share one render world with the same meshes, materials and animation poses. Reuse a stable `ViewId` for each output to retain its own temporal history. Frame scheduling is synchronous by default.

[Explore the RenderGraph](../architecture/render-graph) · [Choose a render path](../architecture/rendering-pipeline)

## Tune mesh submission and lighting

- **GPU-driven mesh submission** is experimental and off by default. Run `cargo run --locked --release --example gpu_driven_lab` and press **F1** for `Off` or **F2** for `Auto`. Myth selects the submission path separately for main, prepass and shadow draw groups. [RenderGraph](../architecture/render-graph)
- **Rectangular area lights** give windows and softboxes a width, height and orientation that shape their highlights. Try Aperture Study to see the effect. Enable PCSS per supported light for sharper contact shadows and softer edges as the gap widens. [Aperture Study](./examples#aperture-study) · [Area lights](../advanced/area-lights) · [Soft shadows](../advanced/soft-shadows)

## Start a project or upgrade from 0.3

[Quick start](./quick-start) · [Upgrade from 0.3](./upgrade-0.4)
