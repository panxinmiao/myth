# Upgrade from Myth 0.3 to 0.4

Use Rust 1.92 or newer. Both releases use wgpu 29. Point your application at a
fixed 0.4.0 checkout and use the examples from that checkout. Before opening any
existing scenes, make a project copy that includes referenced assets and import
inputs. The [quick start](/guide/quick-start) shows the local dependency setup.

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
| `query_main_camera_bundle`, `query_camera_bundle`, `query_light_bundle` or `get_light_bundle` | Read with `main_camera_bundle`, `camera_bundle` or `light_bundle`. Write with `edit_main_camera_bundle`, `edit_camera_bundle` or `edit_light_bundle`. |
| `query_mesh_bundle` | Read the mesh with `mesh(handle)` and modify the transform with `edit_node_transform(handle, edit)`. |
| `get_global_transform(handle)` | `world_transform(handle)` returns `Option<Affine3A>`. Decide explicitly how to handle a missing node. |
| Custom material field access or a custom `RenderableMaterialTrait` implementation | Use the generated `uniforms()`, `uniforms_mut()`, `settings()` and texture accessors. Hand-written materials return their per-instance `MaterialPublicationGate` from `publication_gate()` and hold its write guard during render-relevant changes. Initialize `MaterialSettings::blend_state` in exhaustive struct literals. |
| `GaussianCloudHandle`, `AssetServer::gaussian_clouds` or `add_gaussian_cloud` | Use `GaussianAssetHandle`, `AssetServer::gaussian_assets` and `add_gaussian_asset`. If you build a `GaussianCloud` directly, set its `color_space` to `GaussianColorSpace::SrgbRec709Display` or `LinRec709Display`, then convert it with `try_pack_myth_packed_v1()`. |
| Direct construction or consumption of extracted render rows | Update manual `ExtractedScene` call sites for `RenderRows`. Read preceding transforms with `previous_world_matrix(index)`. Reuse a stable `ViewId` per output with temporal history. |
| `Prefab::animations` containing owned clips | Adapt explicit types and mutation paths to shared `Arc<AnimationClip>` values. Bind actions to the instantiated scene nodes. |
| Direct RenderGraph buffer access, upload or finalization | Use logical resource IDs and `PrepareContext::queue_writes` for uploads. Let the composer compile and publish renderer-managed graphs. Propagate both color and active depth after custom transparent rendering. |
| egui pass input and output | Call `UiFrameInput::run` on the input returned by `UiPass::begin_frame`. Pass the resulting `UiFrameOutput` to `UiPass::end_frame`. |
| A custom winit event bridge | Pass the coordinate scale to `process_window_event`, handle resize separately, and forward relative motion through `process_device_event`. |

Start at a working `Engine::render_active_scene` frame before reintroducing
custom hooks or additional views. Verify resize, camera cuts, cancellation and
history ownership with the actual output configuration.
[Scene and node API](/guide/scene-graph) · [RenderGraph](/architecture/render-graph) · [Multi-view rendering](/guide/render-views) · [Material pipeline overrides](/advanced/material-pipeline-overrides)

## Move projects and assets

1. Scene IO reads and writes v12, the first publicly supported scene format.
   When moving a scene, bring its resource directory and referenced source files.
   Reopen the copy to verify that the asset references resolve.
2. If you use Terrain, retain both the authored source and the cooked dataset.
   Check that the terrain loads when you reopen the scene.
3. Regenerate earlier experimental MGS assets from source for schema `0.13`.
   A Packed MCS `0.1` collision companion requires Gaussian Package `0.17`.
   The reader also accepts Package `0.15` assets with their original PlayCanvas
   companion options. Verify that the replacement assets decode and render
   before replacing deployed copies. These formats are still pre-release.

[Scene persistence](/guide/scene-io) · [Terrain system](/architecture/terrain-system) · [Gaussian migration](/advanced/3dgs-integration)

## Update Python projects

Use Python 3.10 or newer. Install the 0.4.0 binding from the corresponding source
checkout or a matching wheel in a clean virtual environment.

- Replace `GaussianCloud` with `GaussianAsset`, and call
  `scene.add_gaussian_asset(name, asset)` to attach it. For Gaussian assets,
  `color_space` accepts `"srgb_rec709_display"` and `"lin_rec709_display"` in
  place of `"srgb"` and `"linear"`. Texture loading keeps its own color-space
  values.
- Scene and node handles retain their original scene when the active scene changes.
  Use `set_active_scene(scene)` to switch, and stop using a scene's handles after
  `remove_scene(scene)`. Catch exceptions from `App` callbacks at `App.run()`.
- To render a v12 `.mythscene` offscreen, use `Renderer.load_scene()`.
  Keep the scene's asset directory and referenced files with it.
- `render_and_record()` records the output of the current call. Check that the
  scene has an active camera and that the output size and format match the
  recording session. If a call raises `RuntimeError`, any simulation update may
  already have run even though the recording receives no frame index.

[Python installation, embedding and recording](/guide/python)
