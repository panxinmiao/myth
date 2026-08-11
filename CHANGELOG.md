# Changelog

## Unreleased

- Gaussian Package is now current-only schema `0.13`, with explicit listed
  View order, static-WebP media descriptors and thumbnails, Package-space
  structured Markers, ordered Tours, strict cross-reference/media quotas, and
  lazy runtime media bindings. Camera-view handoffs move to schema `0.2`, the
  Package build identity moves to `v0.5`, and MGS remains `0.11`.

## v0.3.0

2026-07-31

v0.3.0 establishes a stable baseline for the work completed since v0.2.0. The opt-in 3D Gaussian Splatting API remains experimental and may continue to evolve in future minor releases.

### Major Changes
- Introduced **SSR (Screen Space Reflections)** as a first-class real-time reflection feature in Myth's high-fidelity renderer.
  - **Hierarchical Screen-Space Tracing:** Uses Hi-Z ray marching against the scene depth pyramid to trace glossy and mirror-like reflections efficiently.
  - **Spatiotemporal Stabilization:** Combines history reprojection, temporal accumulation, and roughness-aware spatial cleanup to reduce shimmer and preserve stable reflection energy.
  - **Scalable Quality Tiers:** Provides Low / Medium / High / Ultra presets that scale trace distance, ray budget, trace resolution, and denoiser cost across different hardware targets.
  - **Scene-Level Controls:** Exposed through `SsrSettings`, allowing per-scene enablement and tuning of intensity, distance, thickness, and denoising behaviour.
  - **Debugging & Validation Workflow:** Includes dedicated debug views together with the `examples/ssr_showroom.rs` reference scene for tuning and regression checks.

- Introduced **SSGI (Screen Space Global Illumination)** as a first-class real-time global illumination feature in Myth's high-fidelity renderer.
  - **Physically Plausible Indirect Lighting:** Adds diffuse bounce lighting to the post-lighting pipeline and merges the result back into HDR scene color through the RenderGraph.
  - **Efficient Screen-Space Ray Tracing:** Uses half-resolution Hi-Z ray marching together with blue-noise driven hemisphere sampling to estimate indirect radiance at low cost.
  - **Spatiotemporal Denoising:** Combines history reprojection, temporal accumulation, and multi-pass A-Trous wavelet filtering to stabilize 1-SPP indirect lighting and remove low-frequency blotches.
  - **Robust Hit Validation:** Includes thickness-aware hit rejection to reduce light leaking on thin surfaces and grazing-angle intersections.
  - **Scalable Quality Tiers:** Provides Low / Medium / High / Ultra presets to scale ray budget and denoiser cost across desktop and constrained hardware targets.

- Introduced a **procedural sky system** powered by a physically-based atmospheric scattering model (Hillaire 2020), enabling high-quality real-time sky rendering with procedural celestial bodies (sun, moon, and stars).
  - Added a `DayNightCycle` component for dynamic time progression, automatically syncing the trajectories of the sun, moon, and star field with scene parameters.

- Overhauled the **RenderGraph** from texture-only SSA tracking into a unified typed-resource system: buffers and textures now share dependency tracking, typed node handles, and transient power-of-two buffer pooling for compatible reuse.
  - Registered or imported resources used by 3D Gaussian Splatting, atmosphere baking, and PMREM/environment processing in the graph for dependency tracking; transient Gaussian scratch buffers use compatible pooled graph allocations.

- Introduced a unified cached bind-group assembly API across `PrepareContext` and `ExtractContext`, centered around a fluent builder plus `myth_bind_group!`. This removes repetitive wgpu boilerplate, unifies static and transient bind-group construction, and ensures that RDG buffer bindings clamp pooled physical allocations back to their logical resource sizes.

- Introduced **Clustered Shading (Forward+)** to reduce the local-light list evaluated by each shaded cluster. The GPU compute pipeline includes:
  - **Precise Light Culling:** High-accuracy view-space frustum vs. sphere intersection testing for reliable light assignment across the logarithmic depth grid.
  - **Bounded Index Allocation:** Uses a global atomic allocator and a configurable per-cluster budget, clamped when necessary to the available global index-buffer capacity.
  - **Parallel Compute:** Uses workgroup memory (`var<workgroup>`) and parallel workgroup execution for cluster assignment.
  - **Visual Profiling:** Added a `ClusterHeatmap` debug view to inspect light density and grid allocation in real-time.

- Introduced Experimental 3D Gaussian Splatting (3DGS) as a first-class rendering primitive behind the `3dgs` feature flag.
  - GPU Sorting: Radix-sort passes order visible splats for alpha compositing without a CPU-side sort.
  - Scene Graph & Post-Processing Integration: Gaussian clouds participate in the render state, scene graph, and High-Fidelity frame composition.
  - Asset Support: Load `.ply`, compressed `.npz` (via `3dgs-npz`), and SPZ v4 `NGSP` files (via `3dgs-spz`) through the async asset server.

### Breaking Changes / Upgrade Notes
- `AppHandler::compose_frame` was replaced by `AppHandler::render(&mut self, &mut Engine, &dyn Window)`. The default implementation calls `Engine::render_active_scene`; custom frame-graph users should call `Engine::compose_frame`, inject their passes, and finish with `FrameComposer::render`.
- `Renderer::begin_frame` now takes an owned `RenderCamera` rather than `&RenderCamera`. `Camera::extract_render_camera` now requires `&mut self` so it can consume one-frame camera-cut state used by temporal effects.
- Replaced `Scene::screen_space` with independent `Scene::ssss`, `Scene::ssr`, and `Scene::ssgi` settings. Use each setting's `set_enabled` method instead of `screen_space.enable_sss` / `screen_space.enable_ssr`.
- `Image::data` is no longer a public `Option<Vec<u8>>`. Read bytes through `Image::data()` or `Image::with_data(...)`; create streaming images with `Image::new_dynamic` and update asset-managed textures through `AssetServer::update_dynamic_texture`.
- `ToneMappingSettings::set_vignette_color` and `vignette_color` now use `Vec3` instead of `Vec4`. A separate final-display gamma control is available through `set_gamma` / `gamma`.
- Removed `RendererInitConfig::required_limits`; renderer initialization now requests the selected adapter's limits. The default `power_preference` changed from `HighPerformance` to `None`, so applications that require a discrete/high-performance adapter should set it explicitly.
- RenderGraph resource handles are now typed and versioned. Low-level code that accessed `TextureNodeId.0` must use `index()`; use `register_texture` / `register_buffer` and the generic `read`, `write`, `mutate`, or `replace` APIs for new graph code. Texture-specific compatibility helpers remain available.
- `FpsCounter` is no longer re-exported from `myth::utils`; it lives in the repository's `myth_dev_utils` support crate for examples and integration tests. Downstream crates should provide their own counter.

### Feature Flags
- The umbrella crate's default features are now `winit`, `gltf`, `http`, and the new `advanced_noise` feature. `advanced_noise` embeds the full blue-noise array used by stochastic rendering passes.
- `3dgs` enables the experimental Gaussian scene/rendering path and binary PLY loading. It is not enabled by default.
- `gaussian-npz` and `gaussian-spz` each imply `3dgs` and add the compressed NPZ and SPZ v4 loaders respectively.
- `egui` enables the optional `myth_egui` facade and Myth-native render-graph UI pass.
- Existing opt-in flags such as `debug_view`, `rdg_inspector`, and `gltf-meshopt` remain opt-in.

### Refactored / Changed
- Unified the 3DGS feature namespace: `3dgs` remains the minimal PLY/runtime feature, format and collision features are now named `3dgs-npz`, `3dgs-spz`, `3dgs-sog`, and `3dgs-voxel`, and `3dgs-full` enables the complete set. The former `gaussian-*` feature names were removed.
- Removed the unused BRDF LUT runtime path, including `BrdfLutFeature`, the ResourceManager BRDF APIs, the `entry/utility/brdf_lut` shader, and the generated `t_brdf_lut` / `s_brdf_lut` global bindings. Built-in physical materials already use the analytic `DFGApprox` path; downstream custom shaders that referenced these undocumented generated bindings must provide their own LUT binding if needed.
- Split egui support into a dedicated `myth_egui` crate with a Myth-native renderer and optional `myth/egui` facade, removing the examples' dependency on `egui-wgpu`.
  - Added stable Myth texture registration for egui via `UiPass::texture_id` / `UiPass::register_texture`, allowing `TextureHandle` values to be shown directly in egui while the backend keeps the GPU view and sampler synchronized.

- Removed the `compose_frame` method from `AppHandler` and narrowed its responsibility to providing only a high-level render trigger, with full render graph orchestration delegated to the `Engine`.
  > _Note: This simplifies `AppRunner` while giving applications an explicit render hook for frame composition. It also improves the extensibility of headless mode — `FrameComposer` can now be accessed directly to attach custom RenderGraph nodes (e.g., offline data extraction or custom compute passes), without being constrained by the window system lifecycle._

- Updated `RenderCamera` in `Renderer::begin_frame` and `ComposerContext` to be passed by value.
  > _Note: This clarifies the architectural intent of `RenderCamera` data as a transient snapshot and removes borrowing dependencies on local variables._

### Added
- Added `#[myth::main]` macro for ergonomic application entry point definition, unifying entry points across Native and WASM platforms.
- Added "dynamic image/texture" support via `Image::new_dynamic` and `AssetServer::update_dynamic_texture`. The update path reuses an existing buffer when the replacement byte length matches, supporting video frames, dynamic UI elements, and procedural textures.
- Added some custom material examples to the Gallery, showcasing the use of custom shader code and material definitions.
- Added some primitive geometry constructors to the API, such as `create_cone`, `create_cylinder`, `create_torus`, etc.
- Added `LIGHT_FLAG_IS_SUN`/`LIGHT_FLAG_IS_MOON` flags to mark celestial directional lights so punctual direct lighting can apply atmospheric transmittance.

### Fixed
- Fixed an issue of UnlitMaterial UV transform not taking effect.
- Fixed an issue causing conflicts in GPU resource ID allocation.
- Fixed SSR temporal jitter and strengthened its diagnostic/debug-view paths.
- Fixed glTF meshopt loading regressions.
- Hardened surface presentation/reconfiguration and egui frame lifecycle handling.

### Engineering & DX (Developer Experience)
* **[Build]** Replaced legacy shell/batch build scripts with a pure-Rust `cargo xtask` workflow, ensuring cross-platform consistency for WebAssembly compilation and Gallery generation.
* **[Gallery]** Redesigned the Gallery infrastructure to support examples and dynamic, parameter-driven standalone applications. Migrated complex examples such as `showcase` and `gltf_viewer` into standalone apps with independent builds, significantly reducing engine `dev-dependencies`.

## v0.2.0

Released 2026-04-07

### Major Changes
- Added a dedicated `myth_macros` crate for generating Material and GPU data structures. The previous complex declarative macros have been removed, making the creation of Materials and GPU data structs simpler and more ergonomic, with a more user-friendly API.
- Refactored the asynchronous asset loading system, introducing a “fire-and-forget” style, ergonomic API. All asynchronous loading logic is now fully handled internally by the engine.
- **Headless Rendering Mode**: Added support for offscreen rendering without a window surface (`Renderer.init_headless`). Ideal for server-side rendering, CI/CD testing, and offline video/image generation.
  - **Synchronous GPU Readback**: Introduced `Renderer.readback_pixels()` for simple, one-shot synchronous GPU-to-CPU pixel data extraction.
  - **Asynchronous Readback Stream**: Implemented `ReadbackStream`, a bounded ring-buffer pipeline for continuous frame readback, with non-blocking submission and an explicit blocking back-pressure option.
- Refactored the shader management and templating system. Shader code is now organized based on functional semantics and responsibility boundaries. The API entry point for creating shader programs has been consolidated and unified, and support has been added for loading custom shaders from external files.

### Added
- Added point light shadows, completing the final piece of the basic lighting system.
- Added a “debug_view” feature, enabling real-time inspection of material base textures (albedo, metalness, roughness) as well as in-frame buffers (depth, normal, SSAO, velocity, and more).
- `AssetServer::load_lut_texture` now supports both `.cube` and `.bin` LUT files, with automatic format detection based on file extension.

### Changes
- Updated a number of crates to latest versions.

### Fixed
- Fixed an issue that caused edge jittering of objects in TAA.

## v0.1.1

Released 2026-03-26

#### Changes
- Use `ehttp` instead of `reqwest`.
- Release python bindings package (`myth-py`) on PyPI.
- Update documentation.

## v0.1.0

Released 2026-03-25

### First release of `Myth Engine`.

Myth is a developer-friendly, high-performance 3D rendering engine written in Rust.

Inspired by the ergonomic simplicity of Three.js and built on the modern power of wgpu, Myth aims to bridge the gap between low-level graphics APIs and high-level game engines.

### Features

* **Core Architecture & Platform**
    * **Cross-platform core**: Native Windows, macOS, and Linux targets, plus WebGPU/WASM and Python bindings. Mobile targets are not part of the current verified support matrix.
    * **Modern Backend**: Built on **wgpu** across Vulkan, Metal, DX12, and WebGPU.
    * **SSA-based Render Graph**: A declarative, compiler-driven rendering architecture. You declare the topological needs, and the engine handles the rest:
        * **Dependency-driven ordering**: The graph orders declared producers and consumers; wgpu derives backend synchronization from recorded resource usage.
        * **Memory Aliasing**: Reuses compatible transient physical textures across logical passes when their lifetimes permit.
        * **Dead Pass Elimination**: Automatically culls rendering workloads.
        * **Arena-backed Per-Frame Rebuild**: Evaluates and compiles the DAG every frame using short-lived arena storage.

* **Advanced Rendering & Lighting**
    * **Physically Based Materials**: Robust PBR pipeline with Clearcoat, Iridescence, Transmission, Sheen, Anisotropy.
    * **Image-Based Lighting (IBL)** + **Dynamic Shadows (CSM)**.
    * **SSAO / SSSS / Skybox**.

* **Post-Processing & FX**
    * **HDR Pipeline** + **Bloom** + **Color Grading** + **TAA / FXAA / MSAA**.

* **Assets & Tooling**
    * **glTF 2.0 assets** including PBR materials, animations, and morph targets.
    * **Asynchronous Asset System** + **Embedded egui Inspector**.

## Diffs

- [Unreleased](https://github.com/panxinmiao/myth/compare/0.3.0...HEAD)
- [v0.3.0](https://github.com/panxinmiao/myth/compare/0.2.0...0.3.0)
- [v0.2.0](https://github.com/panxinmiao/myth/compare/0.1.1...0.2.0)
- [v0.1.1](https://github.com/panxinmiao/myth/compare/0.1.0...0.1.1)
- [v0.1.0](https://github.com/panxinmiao/myth/compare/0.0.1...0.1.0)
