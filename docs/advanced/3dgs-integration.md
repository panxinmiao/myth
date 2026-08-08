# 3D Gaussian Splatting in Myth

Myth treats 3D Gaussian Splatting (3DGS) as a first-class rendering domain beside the polygonal PBR pipeline. Static captures, camera-driven streams, and traditional geometry can share one scene, one depth hierarchy, and the same post-processing chain.

This page is the starting point for application developers. Continue with the task guide that matches what you are building:

- [Load, stream, and deploy Gaussian assets](/advanced/3dgs-streaming)
- [Use the Viewer, camera framing, navigation, and picking](/advanced/3dgs-viewer-navigation)
- [Add proxy-based relighting](/advanced/3dgs-relighting)
- [Understand the runtime architecture](/architecture/gaussian-runtime)

MGS authoring, format validation, and the normative format contract live in the independent [Myth Gaussian documentation](https://panxinmiao.github.io/myth-gaussian-toolchain/). The Engine documentation describes runtime behavior and public APIs; it does not duplicate the MGS wire specification.

## Enable Gaussian rendering

The `3dgs` feature enables the core data model, PLY loading, and rendering path. Most applications can start with `3dgs-full`, which adds every supported source adapter, voxel collision companions, and the glTF/meshopt capabilities used by proxy workflows:

```toml
myth-engine = {
    git = "...",
    branch = "main",
    features = ["3dgs-full"]
}
```

Applications that need a smaller dependency surface can select formats individually:

| Feature | Adds |
| --- | --- |
| `3dgs` | Gaussian scene components, PLY loading, MGS loading, and rendering |
| `3dgs-full` | NPZ, SPZ, SOG, voxel collision, and glTF/meshopt proxy support |
| `3dgs-npz` | NPZ source assets |
| `3dgs-spz` | SPZ v4 source assets |
| `3dgs-sog` | Static SOG v2 and Streamed SOG compatibility |
| `3dgs-voxel` | PlayCanvas/SplatTransform voxel 1.1 collision companions |

::: warning Use the HighFidelity render path
3DGS depends on high-precision depth and correct post-processing composition. Initialize the `App` with `RenderPath::HighFidelity`.
:::

## Choose an asset model

The file extension is only one part of the choice. Decide first whether the complete source should remain resident or whether the runtime should fetch camera-relevant regions on demand.

| Asset model | Entry points | Runtime behavior | Best fit |
| --- | --- | --- | --- |
| Resident source | `.ply`, `.npz`, `.spz`, `.sog`, `meta.json` | Loads the complete CPU source, then uploads GPU pages under a residency budget | Objects, compact scenes, interchange, and comparison |
| Streamed SOG compatibility | `lod-meta.json` | Bootstraps a coarse view and fetches complete SOG chunks as the camera moves | Existing PlayCanvas/SuperSplat deployments |
| Native MGS | `.mgs`, `.myth-gaussian-stream.json` | Selects Regions and Representations, fetches only required resources, and refines atomically | New Myth applications and large spatial scenes |
| Gaussian Package | `.myth-gaussian.json` | Resolves an MGS visual together with authored views, companions, provenance, and legal metadata | Deployable experiences rather than a visual alone |
| Voxel companion | `.voxel.json` + `.voxel.bin`, `.voxel.zip` | Provides collision queries independently of visual streaming | First Person navigation and Point-and-Go |

MGS is the native choice for new streaming pipelines. Streamed SOG remains a supported compatibility path and enters the same GPU residency, preprocess, sort, and composite stages after its chunks have been decoded.

The current MGS contract is pre-release and current-schema-only. The runtime intentionally rejects older experimental assets; recook them with the matching Toolchain instead of relying on a legacy decoder path.

## Minimal loading example

`AssetServer` returns a handle immediately for resident formats. The parsed asset enters storage when loading completes:

```rust
let cloud = engine
    .assets
    .load_gaussian_spz("assets/3dgs/object.spz");

let node = scene.add_gaussian_asset("gaussian_object", cloud);
scene.edit_node(node).set_rotation_euler(
    std::f32::consts::FRAC_PI_2,
    0.0,
    0.0,
);
```

Use the asynchronous MGS or Package entry point when the application must wait for a validated, renderable bootstrap:

```rust
let cloud = engine
    .assets
    .load_myth_gaussian_stream_async("assets/3dgs/city.mgs")
    .await?;
let node = scene.add_gaussian_asset("city", cloud);
```

For a stream, “loaded” means that its initial renderable closure is ready. It does not mean that every authored level has been downloaded. See [Loading and Gaussian streaming](/advanced/3dgs-streaming) for Package loading, HTTP Range requirements, cache policy, and presentation telemetry.

## One rendering path, different source lifecycles

`GaussianAsset` gives the renderer one semantic and paging interface without forcing every source into one expanded CPU layout. Format adapters retain compact source-appropriate pages, and the renderer prepares covariance and appearance on the GPU.

For each view, compatible Gaussian instances contribute to one workset, one point-global depth sort, and one indirect draw. Persistent GPU source pages are separate from that transient camera-dependent workset, so a large loaded asset does not automatically imply that every splat is processed in every frame.

The Gaussian pass reads opaque depth and composites before Bloom and Tone Mapping. `GaussianAppearanceEncoding` records how fitted source colors are encoded, while `RendererSettings::gaussian_compositing_domain` chooses view-wide blending semantics:

- `ReferenceEncoded` preserves the encoded-domain blend commonly learned by classic 3DGS training pipelines, then resolves the completed Gaussian layer to linear premultiplied HDR.
- `LinearLight` converts splats to scene-linear light during preprocess and is the appropriate choice for HDR-centric composition, fog, and relighting.

Both modes retain one globally sorted Gaussian workset. The compositing domain is a view contract, not a reason to split ordering by asset.

## Resource budgets

Loaded point count, selected workset size, GPU residency, and streamed CPU cache are independent limits. A scene can contain more splats than the renderer processes in the current view.

Most applications should begin with a platform-aware preset:

```rust
engine.apply_gaussian_runtime_preset(GaussianRuntimePreset::Balanced);
```

`Performance`, `Balanced`, and `Quality` adjust only Gaussian quality and resource budgets. Advanced applications can then override `RendererSettings::gaussian_workset`, `RendererSettings::gaussian_residency`, `RendererSettings::gaussian_lod`, or the `AssetServer` streaming resource policy.

When comparing formats, keep the camera, viewport, preset, budget strategy, and workset limit fixed. A quality strategy may spend capacity recovered by spatial culling on additional visible detail; that is a different sampling density, not codec overhead. The [streaming guide](/advanced/3dgs-streaming) documents the default budgets and relevant statistics.

## Current boundaries

- Resident PLY, NPZ, SPZ, and SOG assets retain their complete CPU source after loading; use MGS or Streamed SOG for an out-of-core lifecycle.
- `ReferenceEncoded` preserves training-style blending inside the Gaussian layer, but is not an exact final display-referred gamma blend against every possible HDR background.
- Point-and-Go uses straight-line steering and does not provide navmesh pathfinding.
- Visual picking currently reports Gaussian coverage, not opaque mesh hits.
- Relighting currently targets one Scene/main view; multi-camera, XR, and automatic proxy pairing are separate future capabilities.
- The current browser HTTP backend targets the main thread. Node.js and WebWorker execution are not supported targets yet.

## Next steps

- Runtime loading, LOD, budgets, and HTTP deployment → [Loading and Gaussian streaming](/advanced/3dgs-streaming)
- Viewer workflows, robust framing, First Person, and picking → [Viewer and navigation](/advanced/3dgs-viewer-navigation)
- Lighting a captured scene with a proxy mesh → [Gaussian relighting](/advanced/3dgs-relighting)
- Runtime ownership and frame execution model → [Gaussian Runtime Architecture](/architecture/gaussian-runtime)
- Authoring, validating, and publishing MGS → [Myth Gaussian](https://panxinmiao.github.io/myth-gaussian-toolchain/)
- Interactive examples → [Gallery](https://panxinmiao.github.io/myth/gallery/)
