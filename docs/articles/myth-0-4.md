---
title: Myth Engine 0.4.0 release candidate · Streaming 3DGS, GPU-driven rendering and terrain
description: From 0.3.0 to 0.4.0-rc.1, Myth gains paged Gaussian assets, GPU-driven mesh submission, streamed terrain, a native editor and a new multi-view frame pipeline.
date: 2026-12-02
author: Myth Engine
---

# Myth Engine 0.4.0 release candidate · Streaming 3DGS, GPU-driven rendering and terrain

More than 600 commits separate Myth `0.3.0` from `0.4.0-rc.1`. The previous release could render Gaussian splats and PBR meshes in the same frame. In 0.4, a Gaussian canopy can cast a shadow on a mesh trunk, and a camera approaching a large capture can request just the finer pages it needs. Conventional meshes also gain a submission path that lets the GPU select and draw visible instances from thousands sharing the same geometry and material.

The release also introduces a native editor preview and a streaming terrain system. Artists can work on several scenes in one project, edit materials and sequence character and camera animation. A Rust application can load the resulting scenes directly.

## From resident Gaussian clouds to on-demand streaming

Myth 0.3 already loaded PLY, compressed NPZ and SPZ v4 and sorted splats on the GPU. In 0.4, `GaussianAsset` organizes splats into compact pages. The renderer tracks which pages are on the GPU and sorts visible splats from different instances together for each view. Resident assets and streamed assets can participate in the same transparent composition.

- **MGS and Streamed SOG.** MGS supports blockwise 16-bit quantization and codecs that apply rANS entropy coding to pages and codebook tables. Packed MGS reads the index and required byte ranges over HTTP and verifies their integrity. Existing PlayCanvas / SuperSplat hierarchies can stream through their `lod-meta.json` manifests. As the camera approaches, the renderer waits for the required finer pages to finish decoding and uploading before switching levels, avoiding holes during the transition. Ordinary bundled and unpacked SOG v2 assets are also supported as resident sources.
- **Shadows between meshes and splats.** Memory Grove combines a mesh trunk and a canopy of oriented splats. Open it in a desktop browser and press **L** to move the key light and watch their shadows move. Lighting and shadow casting can be enabled per instance, and captured scenes can keep their original radiance appearance by default. Lit splats use approximate normals, and their shadows write depth above an opacity threshold. The SPZ v4 path now preserves and renders all 25 spherical harmonic coefficients in a degree-four asset. [Try Memory Grove](/gallery/?example=memory_grove)
- **Independent visual and collision streaming.** A Gaussian Package can pair an MGS visual with an MCS collision stream. A distant building may need only visible pages. When the character approaches it, the application can request local collision coverage separately.

![Memory Grove in Myth, with a green Gaussian canopy and a mesh trunk under the same light.](../../demo_apps/showcase/scenes/memory_grove/preview.jpg)

3DGS remains experimental and opt-in. This candidate uses three pre-release wire formats, MGS `0.13`, Gaussian Package `0.17` and MCS `0.1`. [Gaussian streaming](../advanced/3dgs-streaming) · [Gaussian and mesh integration](../advanced/3dgs-integration)

## GPU-driven mesh submission and demand-driven render preparation

A forest of trees that share geometry and material can keep instance records on the GPU. A compute shader tests instance bounds against the camera frustum, then indirect draws submit the visible instances. Myth 0.4 can select this path per draw group. The default `Off` mode uses direct CPU submission. `Auto` chooses a path separately for main, prepass and shadow draw groups. `Required` reports which requested group lacks support.

The `gpu_driven_lab` example shows why the choice matters. One workload has **16,384 boxes sharing a single geometry and material bin**. Another splits **4,096 boxes across 4,096 material bins**. The former offers substantial room for instancing. The latter spreads submission cost across many small batches. Switch between `Off` and `Auto` on the same adapter to see how each workload behaves.

The SSA render graph also changes when the CPU prepares GPU resources. Version 0.3 already eliminated passes that could not affect the final output. Version 0.4 prepares pipelines, material bindings, textures and draw plans after that elimination step. Static geometry can share vertex and index pages, and compatible materials can share uniform storage. Disabling an effect can now eliminate part of its CPU setup cost as well as its GPU work. [Render graph](../architecture/render-graph)

## Multiple cameras share the scene and keep their own history

The frame now has three stages called **world update, extraction and rendering**. The world update advances animation and computes transforms. Extraction publishes meshes, material versions and bone poses for all views to share. A game camera and an editor viewport read the same data, then cull, sort and render independently. A scene change journal helps the renderer identify the meshes, poses and other scene data that need fresh preparation.

This matters when the cameras refresh at different rates. A game camera may draw every frame while an editor viewport redraws only occasionally. Each sees the character's current pose, but for motion vectors and TAA, its stable `ViewId` identifies its own last successfully submitted frame. Scheduling is synchronous by default. Native applications can opt into parallel animation sampling, transform updates or a render worker. [Multi-view rendering in 0.4](../guide/whats-new-0.4#render-one-world-from-several-cameras)

## Rectangular lights, contact-hardening shadows and screen-space quality

The new LTC rectangular area lights give emitters a width, height and orientation that shape highlights on metal. **Aperture Study** builds its blades procedurally in Python and lights them with four rectangular softboxes. Each leaves a different reflection along the edges. Supported lights can also use PCSS individually, keeping a shadow sharp at contact and softening its edge as the gap to the receiver grows. [Area lights](../advanced/area-lights) · [Soft shadows](../advanced/soft-shadows)

![Rectangular studio lights form narrow reflections along the metal blades in Aperture Study.](/images/aperture-study-cover.webp)

SSR, SSGI and TAA all shipped in 0.3. In 0.4, SSR follows material shading normals and corrects the reprojection of planar reflections as the camera moves. TAA improves stability for small emissive features under a stationary camera. One SSGI optimization has a particularly direct cost model. The temporal shader used to traverse a 3×3 and a 5×5 neighborhood separately, reading the inner colors twice. One traversal now accumulates both statistics, reducing source-level raw-color reads **from 35 to 26 per valid GI fragment**.

We measured the 1080p Cornell scene on a GTX 1080 Ti using Vulkan, Ultra SSGI and TAA. Each headless run included 120 warmup frames and 180 measured frames. We repeated the comparison with the builds in reverse order. This command collects the same GPU timing metrics on your build.

```sh
cargo run --locked --release --features rdg_bench_support --example ssgi_cornell -- --headless-bench --resolution 1080p --path static --warmup 120 --frames 180
```

The example writes frame and pass timings to `target/screen-space-bench/`.

| Comparison | Result |
| --- | --- |
| Median GPU time for the SSGI temporal pass | 0.2150 ms to 0.1905 ms in both orders, down 11.43% |
| GPU time for the whole command encoder | The median reduction for matched frame numbers was 0.68% and 0.87% in the two orders |
| Final image | 64 frames each with a stationary camera, a turning camera and a moving light. All 192 RGB image pairs matched pixel for pixel |

A separate change uses the order of reads and writes to keep a single copy of SSGI's source color and depth. The persistent texture payload fell from 32 to 20 bytes per output pixel, or **from 63.28 MiB to 39.55 MiB** per retained view at 1080p. This calculation covers only the persistent SSGI texture payload. The memory figures and GPU timings each compare the implementation immediately before and after the corresponding change.

## Streamed terrain for the horizon and the ground underfoot

The new `terrain` feature includes a native terrain preview and an offline cooker. The runtime selects cooked pages using camera distance and screen-space error, then decodes and uploads them within configured budgets. Surfaces can blend PBR layers. Vegetation, roads and water can load by region. World-origin shifts preserve local precision as the camera travels. [Terrain system](../architecture/terrain-system)

**Cedar Crossing** is a 512 × 512 metre valley. Fly above it and the distant ridges can use coarse terrain pages. Press **Tab** to switch to the third-person character, which requests the finest collision pages underfoot independently. While coverage arrives, the character holds its last valid position. The stone bridge has its own collider, so the deck and the riverbed below can both retain their correct heights. [Run Cedar Crossing](../guide/examples#cedar-crossing)

## The native editor, scene documents and Python tools

**The native editor preview** manages multi-scene projects and lets you import models, edit materials and place lights and cameras. A versioned `.mythscene` document records source asset references, node transforms and material overrides. Two scenes can give the same model different finishes. A Rust application can read those edits with `scene-io`. New tooling crates include `myth_project` for project management and `myth_gizmos` for viewport manipulators. [Scene persistence](../guide/scene-io)

**Scene sequences and shot previews** put character actions and camera animation on one timeline. Choose a camera and sample 120 frames at 24 fps for a five-second shot. The editor can inspect an individual frame offscreen, then export an MP4 using the same sampling rules. Video export requires FFmpeg and ffprobe.

**The Python bindings** build on the existing offscreen renderer, pixel readback and type stubs. They add rectangular area lights, shadow filter configuration and resident SOG v2 loading. The existing SPZ v4 loader now returns a `GaussianAsset`. Three new scripts render Aperture Study, exercise offscreen area lights and check offscreen shadows. For batch recording, `render_and_record` accepts only the current call's submitted frame and reports an error when the target size does not match. [Python bindings](../guide/python)

## Try the release candidate or upgrade from 0.3

From the root of the candidate checkout, launch the native editor or run the procedural GPU submission workloads.

```sh
cargo run --locked --release -p myth_editor
cargo run --locked --release --example gpu_driven_lab
```

To render Aperture Study, install the bindings from the same checkout using Python 3.10 or later.

```sh
python -m pip install ./bindings/python
python bindings/python/examples/aperture_study.py --view cover --output aperture-cover.png
```

The minimum Rust version remains 1.92. Port node writes to `scene.edit_node(handle)` and Gaussian scene instances to `GaussianAssetHandle` and `add_gaussian_asset`. The new editor writes v12 scene documents. Save and reopen a project copy with its referenced assets before switching workspaces. Older experimental MGS assets must be regenerated from source for schema `0.13`. [Full upgrade guide](../guide/upgrade-0.4) · [0.4 examples](../guide/examples)
