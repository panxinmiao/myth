# Feature Overview

Myth 0.4 is a Rust rendering engine for interactive scenes and headless rendering. The default build enables `winit`, `gltf`, `http` and `advanced_noise`. Scene documents, streamed terrain and Gaussian rendering each have a separate Cargo feature.

## Capability Matrix

| Domain | Capabilities |
| :--- | :--- |
| **Core architecture** | The SSA-based RenderGraph removes unused passes and reuses compatible transient resources. Multiple cameras share extracted scene data and keep separate view histories. |
| **Platforms and backends** | Desktop rendering on Windows, macOS and Linux through wgpu (Vulkan, Metal or DX12), and WebAssembly in WebGPU browsers. [Python bindings](./python) also expose the engine to scripts. |
| **Lighting** | Clustered forward lighting, image-based lighting, rectangular area lights and cascaded directional shadows. Supported lights can use PCSS for contact-hardening shadows. [Soft shadows](../advanced/soft-shadows) |
| **Materials** | Metallic-roughness PBR with clearcoat, iridescence, transmission, sheen and anisotropy, plus Phong, unlit and custom materials. |
| **Screen-Space FX** | SSAO, SSR, SSGI, SSSS (subsurface scattering) |
| **Post-Processing** | HDR pipeline, Bloom, color grading, TAA / FXAA / MSAA, CAS sharpening |
| **Environment** | Procedural sky (Hillaire 2020 atmospheric scattering), sun/moon/stars, day-night cycle, skybox, HDR environment maps |
| **3D Gaussian splatting** | The experimental `3dgs` renderer draws meshes and splats in one view, with lighting and shadows enabled per Gaussian instance. The core feature loads PLY and streams MGS. `3dgs-full` adds NPZ, SPZ, static and streamed SOG, and resident voxel collision support. [Gaussian integration](../advanced/3dgs-integration) |
| **Terrain** | The native terrain preview (`terrain`) streams cooked pages around the camera and exposes surface and collision queries. [Run Cedar Crossing](./examples#cedar-crossing) · [Terrain system](../architecture/terrain-system) |
| **Assets and scenes** | Asynchronous glTF 2.0 loading supports PBR materials, animation and morph targets. Enable `gltf-meshopt` for meshopt-compressed assets and `scene-io` to load and save `.mythscene` documents. [Scene I/O](./scene-io) |
| **Tooling** | The native editor preview imports models, edits materials and keyframes cameras. Enable `egui` for UI integration, `rdg_inspector` for RenderGraph inspection or `debug_view` for rendering debug views. [Editor quick start (Chinese)](/zh/editor/quick-start) |
| **Frame capture** | Windowed and headless apps can capture a submitted final-LDR frame. Headless apps also offer synchronous pixel readback and a non-blocking readback stream for continuous export. [Headless rendering](../advanced/headless-rendering) |

## Design Trade-offs

- Applications choose their own physics, audio and networking libraries. Myth supplies the scene, animation and rendering systems.
- The renderer can run without a window or use an existing event loop. Frame scheduling is synchronous by default. GPU-driven mesh submission is experimental and off by default. On a supported adapter, `GpuDrivenMode::Auto` uses GPU culling and indirect draws for eligible groups and direct CPU submission for the rest. [What's new in 0.4](./whats-new-0.4)
- Render passes declare which resources they read and write. The graph derives execution order and resource lifetimes, and wgpu performs backend state transitions. [RenderGraph](../architecture/render-graph)

## Render Paths at a Glance

Choose a render path with `RendererSettings`.

- **`RenderPath::HighFidelity`** is the default. Its HDR pipeline supports tone mapping, bloom, screen-space effects, TAA, FXAA and the optional Gaussian renderer. Scene and view settings determine which passes run.
- **`RenderPath::BasicForward`** renders in LDR and supports PBR materials, lighting, shadows and hardware MSAA. Choose it when the scene only needs forward shading.

See [Render Paths & Frame Composer](/architecture/rendering-pipeline) for details.

## Next Steps

- Build a first scene with the [quick start](./quick-start) and [scene and node guide](./scene-graph).
- Explore the [0.4 examples](./examples) or [upgrade a 0.3 project](./upgrade-0.4).
