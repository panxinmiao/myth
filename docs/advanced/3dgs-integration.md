# 3D Gaussian Splatting (3DGS) Hybrid Rendering

Myth integrates 3D Gaussian Splatting as a first-class rendering domain alongside the traditional polygonal PBR pipeline. The current release provides a practical static Gaussian pipeline, with the PlayCanvas / SuperSplat SOG v2 ecosystem as its first compatibility target.

## 1. Enabling 3DGS

`3dgs` enables the core data and rendering support. File formats are separate features, so applications only need to enable the formats they use:

```toml
myth = {
    git = "...",
    branch = "main",
    features = ["3dgs", "gaussian-npz", "gaussian-spz", "gaussian-sog"]
}
```

| Feature | Purpose |
| --- | --- |
| `3dgs` | Gaussian scene components and rendering pipeline |
| `gaussian-npz` | Compressed NPZ clouds |
| `gaussian-spz` | SPZ v4 clouds |
| `gaussian-sog` | Static PlayCanvas / SuperSplat SOG v2 assets |

## 2. Loading and Rendering

Loading through `AssetServer` returns a handle immediately. The asset enters the scene once parsing completes:

```rust
let npz_cloud = engine
    .assets
    .load_gaussian_npz("assets/3dgs/point_cloud.npz");
let spz_cloud = engine
    .assets
    .load_gaussian_spz("assets/3dgs/scene.spz");
let sog_cloud = engine
    .assets
    .load_gaussian_sog("assets/3dgs/scene.sog");

let node = scene.add_gaussian_cloud("gaussian_cloud", sog_cloud);
scene.edit_node(node).set_rotation_euler(
    std::f32::consts::FRAC_PI_2,
    0.0,
    0.0,
);
```

Use the async API when you need to wait for parsing to finish:

```rust
let cloud = engine
    .assets
    .load_gaussian_sog_async("assets/3dgs/scene.sog")
    .await?;
```

`gaussian-sog` accepts both static SOG v2 layouts:

- a bundled `.sog` ZIP exported by SuperSplat;
- an unpacked `meta.json`, with its lossless WebP / PNG streams resolved relative to the metadata file. Local paths and HTTP / WASM asset sources use the same entry point.

If the bytes are already in memory, call the low-level decoder directly:

```rust
use std::io::Cursor;

let cloud = myth::load_gaussian_sog(Cursor::new(sog_bytes))?;
let handle = engine.assets.gaussian_clouds.add(cloud);
```

The low-level `load_gaussian_sog` function only decodes bundled `.sog` archives. Use `AssetServer` for an unpacked layout and its related streams.

::: warning High-Fidelity Path Required
3DGS depends on a high-precision depth buffer and post-processing compositing. Explicitly use `RenderPath::HighFidelity` when initializing the `App`.
:::

## 3. SOG v2 Compatibility Boundary

The current slice strictly targets static SOG v2 assets. The loader validates the metadata version, stream dimensions, palettes, and index ranges, then decodes means, quaternions, scales, SH data, and the antialias flag. The result is converted into the existing `GaussianCloud`, so it can reuse today's scene component and hybrid rendering path.

Because this compatibility path expands every point to a fixed 128 B and uploads the full SH table through one storage buffer, its default budget is one million splats on native targets and 500,000 on WASM. Self-contained `.sog` archives must contain every referenced stream; unpacked metadata accepts safe relative paths only and does not follow absolute URLs or missing-bundle external fallbacks. Very large scenes, extreme scales, and paged residency belong in the next runtime stage rather than a larger static-loader limit.

Official **Streamed SOG** is not “download a static SOG in full and then load it.” It also requires an LOD manifest, hierarchy tree, node range requests, caching, and residency state. Myth will implement it as a separate streaming asset pipeline; the current `gaussian-sog` feature does not claim those capabilities.

## 4. Hybrid Rendering Pipeline

Myth's 3DGS pipeline shares depth and color conventions with PBR frame composition:

1. **Depth occlusion:** Gaussian rasterization reads the depth buffer produced by opaque geometry, allowing meshes and Gaussian scenes to occlude one another correctly.
2. **Color space:** Projection, color conversion, and composition happen in linear space before the result goes through shared post-processing such as Bloom and Tone Mapping.

## Next Steps

- Understand the boundary between static import, streaming assets, and the runtime → [Gaussian Runtime Architecture & Roadmap](/architecture/gaussian-runtime)
- Understand where 3DGS sits in a frame → [Render Paths & Frame Composer](/architecture/rendering-pipeline)
- Try the 3DGS demo live → [Gallery](https://panxinmiao.github.io/myth)
