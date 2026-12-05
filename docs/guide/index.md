---
description: Find the Myth Engine documentation for starting a Rust or Python project, building a scene, and integrating rendering, Gaussian splats or terrain.
---

# Myth Engine documentation

[What’s new in Myth 0.4](./whats-new-0.4.md)

## Start a project

- [Quick start](./quick-start.md) builds a first Rust application that displays a textured cube.
- [Python bindings](./python.md) covers installation, scene creation and offscreen rendering.
- [Upgrade from 0.3 to 0.4](./upgrade-0.4.md) covers feature flags, API changes and moving existing assets.
- [Feature overview](./features.md) helps you select capabilities and Cargo features for your project.

## Build scenes and render

- [Scene graph](./scene-graph.md) covers nodes, transforms, cameras and lights.
- [Assets, glTF and animation](./assets-animation.md) explains importing and playing scene assets.
- [Saving scenes and resources](./scene-io.md) covers loading, saving, asset references and packaging.
- [Render paths and frame composition](../architecture/rendering-pipeline.md) explains renderer settings, outputs and custom passes.
- [Multi-view rendering](./render-views.md) shows how to render several cameras from one scene update.
- [Headless and offscreen rendering](../advanced/headless-rendering.md) covers rendering to a texture and reading back the result.

## Work with large 3D assets

- [Gaussian integration](../advanced/3dgs-integration.md) covers supported formats and combining splats with ordinary scene geometry. See [loading and streaming](../advanced/3dgs-streaming.md) for large assets.
- [Terrain system](../architecture/terrain-system.md) introduces authoring, cooking, runtime streaming and surface queries.

[WebGPU gallery](/gallery/) · [Run the examples](./examples.md)
