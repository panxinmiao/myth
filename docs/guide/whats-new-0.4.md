---
title: What's new in Myth 0.4
description: Myth 0.4 introduces a three-stage frame pipeline, demand-driven RenderGraph preparation, GPU-driven mesh submission, streamed Gaussian assets and terrain, and a native scene editor preview.
---

# What's new in Myth 0.4

Myth 0.4.0 reorganizes how a scene becomes a frame. The renderer can reuse work across frames and views, and applications can stream large Gaussian scenes and terrain. The release also adds a scene authoring workflow and expands the lighting, material and animation APIs.

## Three-stage frame pipeline and multi-view rendering {#frame-pipeline}

Scene update, extraction and view rendering are separate stages. A world update produces a `SceneFrame`. The renderer then prepares a `RenderWorldFrame` that multiple views can share. A game camera, an offscreen monitor and a capture view can read the same meshes, materials and animated poses. Each view chooses its own camera and output size, culls and sorts independently, and tracks its own temporal history with a stable `ViewId`.

The scene records changes to transforms, topology and render components so the renderer can reuse derived data when inputs stay the same.

[One Scene, Multiple Views](../articles/multi-view-rendering) · [Multi-view rendering guide](./render-views) · [Render paths and frame composition](../architecture/rendering-pipeline)

### Parallel scene updates and native frame scheduling {#native-frame-scheduling}

Native Rust applications can enable the `parallel_animation` and `parallel_transforms` Cargo features independently and opt into each mode per scene. When there is enough work, Myth can sample multiple animation mixers in parallel and apply their poses in order. It can also update world transforms in disjoint subtrees in parallel. Small or sparse transform updates stay serial.

In pipelined mode, `NativeFramePipeline` lets a worker update the world for the next frame while the calling thread renders the views already extracted for the current frame and handles window presentation. Applications can also hand owned view snapshots to a dedicated render thread through `NativeRenderWorker`. `App` and `Renderer` use synchronous scheduling by default.

## Demand-driven RenderGraph preparation {#render-graph}

The RenderGraph now removes unused passes before preparing their GPU pipelines, bindings and scene data. Disabling an effect can also avoid its associated CPU preparation. Compatible materials can share uniform buffers, and compatible static meshes can share GPU geometry pages.

The renderer publishes persistent graph resources and advances temporal history after the frame reaches the queue. If a frame is abandoned, the next attempt can use the history of the last submitted frame.

[RenderGraph architecture](../architecture/render-graph) · [Shared material buffers](../advanced/shared-material-buffers)

## GPU-driven mesh submission {#gpu-driven-meshes}

An experimental submission path keeps eligible mesh instances resident on the GPU, culls them in compute shaders and issues indirect draws. `GpuDrivenMode::Auto` chooses between GPU and direct CPU submission separately for the main draw, depth prepass and shadow draw families. `Required` reports which requested family lacks support. The default is `Off`.

## Paged Gaussian assets, streaming and lighting {#gaussian-splatting}

- **Paged assets and streaming.** `GaussianAsset` stores splats in compact pages. Resident PLY, NPZ, SPZ and SOG v2 assets share the rendering runtime with streamed sources. MGS and Streamed SOG load pages on demand. Packed MGS can fetch and verify individual ranges over HTTP. Each view selects a level of detail and retains its current level while the replacement is loading.
- **Lighting and shadows.** Meshes and splats can cast shadows onto each other. Gaussian lighting and shadow casting are opt-in per instance. The default uses the asset's stored radiance. The SPZ v4 path now retains all 25 spherical harmonic coefficients for degree-four assets.
- **Scene packages and collision.** A Gaussian Package can include saved views, tours and markers, and pair an MGS visual with an MCS collision stream. The application can load collision coverage around a character independently of the pages needed by the camera.

Enable `3dgs` for the experimental runtime, or `3dgs-full` for the complete set of source formats and voxel collision. MGS `0.13`, Gaussian Package `0.17` and MCS `0.1` are pre-release formats.

[Gaussian integration](../advanced/3dgs-integration) · [Loading and streaming](../advanced/3dgs-streaming) · [Myth Collision Stream](../architecture/myth-collision-stream)

## Streamed terrain and large-world coordinates {#terrain}

The native `terrain` preview cooks source heightfields into paged datasets. At runtime, the renderer selects levels of detail around the camera. Gameplay can request surface and collision data around a character, with world-origin shifting to preserve local precision as the character travels. The terrain workflow supports PBR layers, vegetation, roads and water.

[Terrain system](../architecture/terrain-system)

## Native editor and versioned scene files {#editor-and-scene-io}

The native editor preview manages multi-scene projects. It can import and reimport assets, edit materials and scene objects, recover work and put character animation and cameras on a shared timeline. It can preview individual frames and export shots to video with FFmpeg and ffprobe.

A versioned `.mythscene` document stores the scene along with its references to source assets. The `scene-io` Cargo feature lets a Rust application load, save and validate these documents independently of the editor. Myth 0.4 introduces v12 as the first publicly supported scene format.

[Scene I/O and asset references](./scene-io) · [Scene persistence](../architecture/scene-persistence)

## Lighting, materials and image quality {#lighting-and-image-quality}

- **Rectangular area lights** use LTC shading for lights with dimensions and orientation, such as windows and softboxes. Supported lights can use PCSS to keep shadows sharp at contact and soften them as the distance between the occluder and receiver increases. PCF remains the default.
- **Material controls** include explicit blending plus overrides for depth, shadows and transparent drawing order.
- **Screen-space effects** have improved reprojection and lower costs in specific passes. SSR uses material shading normals and corrects planar-reflection reprojection as the camera moves. SSGI reduces repeated color reads and persistent texture storage. TAA improves stability for small emissive details under a stationary camera.

[Area lights](../advanced/area-lights) · [Soft shadows](../advanced/soft-shadows) · [Material pipeline overrides](../advanced/material-pipeline-overrides)

## Animation, interaction and frame capture {#runtime-apis}

Animation actions gain frame-crossing events and controls for phase and loop count. Camera updates can animate pose, field of view and orthographic size while preserving temporal history. Applications can still request an explicit camera cut.

`Camera::screen_ray` and `Scene::raycast` support CPU picking of static triangle meshes. Gaussian scenes have a separate asynchronous visual picker for a submitted view. Windowed and headless applications can also request a one-shot readback of the final LDR frame.

[Assets and animation](./assets-animation) · [Gaussian navigation and picking](../advanced/3dgs-viewer-navigation) · [Offscreen rendering and capture](../advanced/headless-rendering)

## Python bindings and WebGPU compatibility {#python-and-webgpu}

Python can load saved `.mythscene` files and render them offscreen without writing back to disk. Applications can switch and remove scenes, add or remove nodes, and catch callback exceptions from `App.run()`. glTF loading supports meshopt compression, and `App` and `Renderer` both load resident Gaussian assets. Python also exposes rectangular area lights and shadow filter controls.

`render_and_record()` captures the output submitted by the current call. WebGPU builds include a compatibility upload path for affected WebKit browsers.

[Python bindings](./python)

## Start using 0.4 {#getting-started}

[Rust quick start](./quick-start) · [Upgrade from 0.3](./upgrade-0.4) · [Run the examples](./examples)
