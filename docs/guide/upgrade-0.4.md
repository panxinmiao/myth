# Upgrade from Myth 0.3 to 0.4

Use Rust 1.92 or newer. Both releases use the wgpu 29 API line. For a
pre-release evaluation, build against an exact 0.4 checkout and use the examples
from that same checkout. The [quick start](/guide/quick-start) shows the local
dependency setup.

## Set your features

The default feature list still enables `winit`, `gltf`, `http` and
`advanced_noise`. If you disable defaults, declare the features required by
your application explicitly.

| Need | 0.4 setting |
| --- | --- |
| Scene documents and a project asset workflow | Enable `scene-io`. Add `terrain` in consumers that open scenes with Terrain components. |
| Gaussian NPZ / SPZ | Replace `gaussian-npz` / `gaussian-spz` with `3dgs-npz` / `3dgs-spz`. Use `3dgs-full` for all supported import formats and voxel collision. |
| RenderGraph inspection | Enable `rdg_inspector`. The separate `debug_view` flag enables rendering debug views. |
| Parallel scene work | `parallel_animation` and `parallel_transforms` make native parallel modes available. Configure each mode explicitly. |

The default frame scheduler remains synchronous. GPU-driven mesh submission
starts at `GpuDrivenMode::Off`. Native frame workers and driver pipeline caches
are explicit opt-ins with their own workload and platform requirements.

## Port scene and rendering code

| 0.3 code or contract | 0.4 migration |
| --- | --- |
| `scene.node(&handle).set_position(...)` | Use `scene.edit_node(handle).set_position(...)` for edits and `scene.node(handle)` for reads. |
| `get_*_bundle` / mutable bundle queries | Choose the corresponding read bundle or its `edit_*_bundle` callback. Preserve mutation tracking by using the narrowest edit API. |
| `get_global_transform(handle)` | `world_transform(handle)` returns `Option<Affine3A>`. Decide explicitly how to handle a missing node. |
| Custom material field access or a custom `RenderableMaterialTrait` implementation | Use the generated `uniforms()`, `uniforms_mut()`, `settings()` and texture accessors. Hand-written materials provide a per-instance publication gate. Initialize `MaterialSettings::blend_state` in exhaustive struct literals. |
| Direct construction or consumption of extracted render rows | Update manual `ExtractedScene` call sites for `RenderRows`. Read preceding transforms with `previous_world_matrix(index)`. Reuse a stable `ViewId` per output with temporal history. |
| `Prefab::animations` containing owned clips | Adapt explicit types and mutation paths to shared `Arc<AnimationClip>` values. Bind actions to the instantiated scene nodes. |
| Direct RenderGraph buffer access, upload or finalization | Use the logical resource IDs and the prepare-context upload or binding helpers. Let the composer compile and publish renderer-managed graphs. Propagate both colour and active depth after custom transparent rendering. |
| egui pass input and output | Run UI code through the `UiFrameInput` returned by `begin_frame`. Pass the resulting `UiFrameOutput` to `end_frame`. |
| A custom winit event bridge | Pass the coordinate scale to `process_window_event`, handle resize separately, and forward relative motion through `process_device_event`. |

Start at a working `Engine::render_active_scene` frame before reintroducing
custom hooks or additional views. Verify resize, camera cuts, cancellation and
history ownership with the actual output configuration.
[Scene and node API](/guide/scene-graph) · [RenderGraph](/architecture/render-graph) · [Render paths](/architecture/rendering-pipeline) · [Material pipeline overrides](/advanced/material-pipeline-overrides)

## Move projects and assets

1. Copy the entire project, including relative source assets and import inputs.
   Open the copy in 0.4. Save, reopen and audit the references before updating
   the working copy. Scene IO writes version 12. Older editors may reject a
   document saved in the new format.
2. For Terrain previews, retain the authored source separately from the cooked
   dataset and revalidate it after migrating the scene. Runtime-resident pages
   rebuild when the scene is reopened.
3. Port `GaussianCloudHandle` and `add_gaussian_cloud` to
   `GaussianAssetHandle` and `add_gaussian_asset`. Replace earlier experimental
   MGS assets with schema 0.13 versions. A Packed MCS 0.1 collision companion
   requires Gaussian Package 0.17. The reader also accepts existing Package 0.15
   assets with their original PlayCanvas companion options. Validate the full
   decode before replacing deployed assets. These formats remain pre-release.
4. Smoke-test the actual Python wheel in a clean environment. Update the
   resident Gaussian class and appearance names where used. Recording now
   reflects the current submitted frame, with errors for incompatible output
   and calls that cannot produce a recordable frame.

[Scene persistence](/guide/scene-io) · [Terrain system](/architecture/terrain-system) · [Gaussian migration](/advanced/3dgs-integration) · [Python binding](/guide/python)
