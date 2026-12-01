---
title: What's new in Myth 0.4
description: Explore mesh and Gaussian lighting, streamed terrain, editable scenes and multi-camera rendering in the Myth 0.4 release candidate.
---

# What's new in Myth 0.4

Release candidate `0.4.0-rc.1`.

## Light a Gaussian canopy and a mesh trunk together

![A teal Gaussian canopy on a mesh trunk over a basalt tray in Myth's Memory Grove scene](/images/showcase-memory-grove.webp)

Memory Grove combines a mesh trunk with oriented Gaussian foliage. Both can cast and receive shadows.

The experimental Gaussian renderer supports lighting and shadow casting per instance. Large datasets can use MGS or Streamed SOG to bring finer pages into memory as a camera approaches. Packed MGS uses HTTP Range requests and verifies the fetched ranges against its index. A pre-release Gaussian Package can pair an MGS visual with an MCS collision stream, so an application can request collision coverage independently of visual detail. [Run Memory Grove](./examples#memory-grove) · [Gaussian streaming](../advanced/3dgs-streaming) · [Collision streams](../architecture/myth-collision-stream)

## Walk across a streamed valley

![The stone bridge, river and wooded slopes in Myth's Cedar Crossing terrain scene](/images/showcase-cedar-crossing.webp)

Cedar Crossing uses a 512 × 512 metre terrain dataset. The native terrain preview streams cooked pages by camera demand and exposes surface and collision queries for character controllers.

[Run Cedar Crossing](./examples#cedar-crossing) · [Terrain architecture](../architecture/terrain-system)

## Take a scene from the editor into Rust

A `.mythscene` stores transforms, material edits and references to source assets. Enable `scene-io` to load the saved document in a Rust app.

Launch the native editor preview from the release-candidate checkout with Rust 1.92 or newer.

```sh
cargo run --locked --release -p myth_editor
```

[Save and load a scene](./scene-io)

## Render one world from several cameras

A game camera and an editor viewport can share the same extracted meshes, materials and animation poses. The three-stage frame pipeline publishes the updated scene, extracts a shared render world, then renders each view with its own camera, output and temporal history. Within a frame, the RenderGraph prepares resources for the passes that survive dead-pass elimination. Synchronous scheduling remains the default.

[Explore the RenderGraph](../architecture/render-graph) · [Choose a render path](../architecture/rendering-pipeline)

## Tune mesh submission and lighting

- **GPU-driven mesh submission** is experimental and off by default. In `Auto` mode Myth selects a path for each main, prepass and shadow draw family. Eligible families use GPU culling and indirect draws, while others use direct CPU submission. Choose `Required` to report an unsupported family during integration. [RenderGraph](../architecture/render-graph)
- **Rectangular area lights** give windows and softboxes a width, height and orientation that shape their highlights. Enable PCSS per supported light to keep shadows sharp at contact and soften their edges as the gap widens. [Area lights](../advanced/area-lights) · [Soft shadows](../advanced/soft-shadows)

## Start a project or upgrade from 0.3

[Quick start](./quick-start) · [Upgrade from 0.3](./upgrade-0.4)
