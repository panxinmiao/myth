# 3D Gaussian Splatting in Myth

Myth treats 3D Gaussian Splatting (3DGS) as a first-class rendering domain beside the polygonal PBR pipeline. Static captures, camera-driven streams, and traditional geometry can share one scene, one depth hierarchy, and the same post-processing chain.

This page is the starting point for application developers. Continue with the task guide that matches what you are building:

- [Load, stream, and deploy Gaussian assets](/advanced/3dgs-streaming)
- [Use the Viewer, camera framing, navigation, and picking](/advanced/3dgs-viewer-navigation)
- [Understand the runtime architecture](/architecture/gaussian-runtime)

MGS authoring, format validation, and the normative format contract live in the independent [Myth Gaussian documentation](https://panxinmiao.github.io/myth-gaussian-toolchain/). The Engine documentation describes runtime behavior and public APIs; it does not duplicate the MGS wire specification.

## Enable Gaussian rendering

The `3dgs` feature enables the core data model, PLY loading, rendering, MGS, and the experimental MCS schema/range/Package bootstrap. Most applications can start with `3dgs-full`, which adds every supported Gaussian source adapter and resident voxel collision companions. General glTF/meshopt loading remains available independently through `gltf-meshopt`.

To evaluate an Engine source checkout, add it as a dependency and adjust the path to that checkout.

```toml
[dependencies]
myth-engine = { path = "../myth-engine", features = ["3dgs-full"] }
```

Applications that need a smaller dependency surface can select formats individually:

| Feature | Adds |
| --- | --- |
| `3dgs` | Gaussian scene components, PLY/MGS loading, rendering, and experimental MCS range/Package bootstrap |
| `3dgs-full` | NPZ, SPZ, SOG, and voxel collision support |
| `3dgs-npz` | NPZ source assets |
| `3dgs-spz` | SPZ v4 source assets |
| `3dgs-sog` | Static SOG v2 and Streamed SOG compatibility |
| `3dgs-voxel` | PlayCanvas/SplatTransform voxel 1.1 collision companions |

::: warning Use the HighFidelity render path
3DGS depends on high-precision depth and correct post-processing composition. Initialize the `App` with `RenderPath::HighFidelity`.
:::

## Upgrade from Myth 0.3

| In 0.3 | In 0.4 |
| --- | --- |
| Cargo features `gaussian-npz` and `gaussian-spz` | `3dgs-npz` and `3dgs-spz`, which both enable `3dgs` |
| `GaussianCloudHandle` and `AssetServer::gaussian_clouds` | `GaussianAssetHandle` and `AssetServer::gaussian_assets` |
| `Scene::add_gaussian_cloud` and `Scene::set_gaussian_cloud` | `Scene::add_gaussian_asset` and `Scene::set_gaussian_asset` |
| `Scene::gaussian_clouds` component map | `Scene::gaussian_asset(node)` for the asset handle or `Scene::gaussian_instance(node)` for instance settings |

The loader names for PLY, NPZ, and SPZ are unchanged. If you construct a
`GaussianCloud` yourself, convert it with `try_pack_myth_packed_v1()` before
adding it to `gaussian_assets`. Start with the same resident capture and
camera when checking the upgrade. For untagged SPZ files, verify the
[coordinate-frame setting](/advanced/3dgs-streaming#untagged-spz-coordinate-frames)
before applying a compensating scene transform.

## Choose an asset model

The file extension is only one part of the choice. Decide first whether the complete source should remain resident or whether the runtime should fetch camera-relevant regions on demand.

| Asset model | Entry points | Runtime behavior | Best fit |
| --- | --- | --- | --- |
| Resident source | `.ply`, `.npz`, `.spz`, `.sog`, `meta.json` | Loads the complete CPU source, then uploads GPU pages under a residency budget | Objects, compact scenes, interchange, and comparison |
| Streamed SOG compatibility | `lod-meta.json` | Bootstraps a coarse view and fetches complete SOG chunks as the camera moves | Existing PlayCanvas/SuperSplat deployments |
| Native MGS | `.mgs`, `.myth-gaussian-stream.json` | Selects Regions and Representations, fetches only required resources, and refines atomically | New Myth applications and large spatial scenes |
| Gaussian Package | `.myth-gaussian.json` | Resolves a typed Gaussian visual with an ordered scene guide, companions, provenance, and legal metadata | Deployable experiences with a scene guide |
| Voxel companion | `.voxel.json` + `.voxel.bin`, `.voxel.zip` | Provides collision queries independently of visual streaming | First Person navigation and Point-and-Go |
| Experimental MCS companion | `.mcs` in Package 0.17 | Authenticates a bounded index, then resolves pinned collision Pages for coverage-driven Walk | Large scenes that need spatially streamed CPU collision |

MGS is the native choice for new streaming pipelines. Streamed SOG remains a supported compatibility path and enters the same GPU residency, preprocess, sort, and composite stages after its chunks have been decoded.

Myth reads MGS `0.13`, the wire schema for the MGS 1.0 Freeze Candidate. Use
the [streaming guide](/advanced/3dgs-streaming#load-mgs-and-gaussian-packages)
to recook older experimental assets with a matching Toolchain.

## Portable Package scene guides

Gaussian Package `0.17` defines a portable scene-guide contract. It can bind a
resident Gaussian source, a Streamed SOG source, or an MGS `0.13` visual. The
reader also accepts Package `0.15` within its original PlayCanvas collision
companion contract. New documents and Packed MCS companions require `0.17`.
Every Package requires `defaultLocale` and a
`localizations` array. Authored locale tags use `myth.portable-locale-v1`: at
most 35 ASCII bytes, a canonical lower-case language, optional Title-Case
script, optional upper-case or numeric region, and bounded lower-case variants.
Extensions, private use, aliases, duplicate variants, non-canonical case, and
underscores are rejected. A Package carries at most 16 locales. Resolution
tries the exact request, removes variants right-to-left, then removes region
and script, and finally selects the authored default; it never uses platform
locale services or per-field fallback.

The top-level `views`, `markers`, and `tours` are the complete default-locale
Guide. Every non-default localization must contain exactly the same canonical
View, Marker, and Tour ids. View and Tour overlays replace their explicit
nullable labels. A Marker overlay replaces its explicit nullable label and its
complete content sequence, including localized plain text, HTTPS links,
alternative text, and authenticated static-WebP images. Cameras, thumbnails,
anchors, reveal Views, Tour repeat/stops/pacing/transitions, companions, and
transforms remain language-neutral and cannot appear in an overlay.

`listedViews` remains the explicit public View order; it may be empty or name
only a subset of canonical id-ordered `views`, and the default View is never
inserted implicitly. Every Tour requires a closed `none` or `loop` repeat
policy. Every stop requires an integer `dwellMilliseconds` in `1000..=60000`
and a closed `smooth` or `instant` transition; repeats preserve their authored
order. These are portable playback inputs, not permission to start playback
without an explicit user Play action. Package publication identities use the
independent `v0.7` domain. Rebuild unsupported Package generations from their
source inputs to generate new build keys and digests. Unknown fields, duplicate
ids, incomplete overlays, missing references, orphan media, non-HTTPS links,
and media aliases are rejected.

Portable media descriptors carry `image/webp`, decoded dimensions, and a
resource-catalog id. Default and localized Marker references share one closed
media catalog, the same reference accounting, and the same limits. A Package
admits at most 512 images and 16 MiB of encoded guide media; generic images are
limited to 2 MiB, 2048 pixels on either side, and 4,194,304 decoded pixels.
View thumbnails are exactly 512 by 288 and at most 256 KiB. The Package
resource catalog is bounded at 1024 members, and the complete manifest remains
bounded at 8 MiB.

`GaussianPackageAsset::media_bindings()` exposes each descriptor together with
its validated relative URI, length, and SHA-256 without fetching image bytes.
This lets shells lazy-load only visible thumbnails while the Gaussian visual
bootstraps independently. `listed_views()` resolves the explicit presentation
order. `GaussianPackage::resolve_localization()` and
`GaussianPackageAsset::resolve_localization()` expose one borrowed, fully
resolved Guide while preserving the base camera, placement, and Tour state.
Camera handoffs remain current-only schema `0.2`: they carry only active View
state plus opaque Package recipe/build digests, so localized Guide data and the
Package identity-domain change do not alter their shape. Active Views retain
their thumbnail references, while a newly captured View cannot inherit a
thumbnail because a camera capture is not a media upload.

Package 0.17 can bind one Packed MCS 0.1 collision companion to an MGS visual.
Its companion-level `packedIndexDigest` authenticates exactly Header +
Metadata + Root, while the catalog `byteLength` constrains the complete file.
The authenticated MCS source digest must match the Package visual's trusted MGS
root. The runtime preserves the authored `resourceToPackage` directly; the
legacy PlayCanvas 180-degree Y adapter is not applied. Loading such a Package
publishes only an authenticated collision bootstrap. Direct query users must
still create and resolve a complete regional demand before obtaining a
synchronous snapshot. `MythCollisionWalkSession` performs that planning for
Walk: it queues Package-owned background demands, keeps the controller frame
unchanged while required coverage is pending, and validates explicit spawn
candidates against authenticated collision. The Viewer uses the rendered
Gaussian pick as a hint only; it never substitutes rendered depth for MCS
collision authority.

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

The Gaussian pass reads opaque depth and composites before Bloom and Tone Mapping. `GaussianColorSpace` records the KHR display-referred Rec.709 color space declared by the asset, while `RendererSettings::gaussian_compositing_domain` chooses view-wide blending semantics:

- `ReferenceEncoded` preserves the encoded-domain blend commonly learned by classic 3DGS training pipelines, then resolves the completed Gaussian layer to linear premultiplied HDR.
- `LinearLight` converts splats to scene-linear light during preprocess and is the appropriate choice for HDR-centric composition, fog, and native Gaussian lighting.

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
- The current browser HTTP backend targets the main thread. Node.js and WebWorker execution are not supported targets yet.

## Next steps

- Runtime loading, LOD, budgets, and HTTP deployment → [Loading and Gaussian streaming](/advanced/3dgs-streaming)
- Viewer workflows, robust framing, First Person, and picking → [Viewer and navigation](/advanced/3dgs-viewer-navigation)
- Runtime ownership and frame execution model → [Gaussian Runtime Architecture](/architecture/gaussian-runtime)
- Authoring, validating, and publishing MGS → [Myth Gaussian](https://panxinmiao.github.io/myth-gaussian-toolchain/)
- Interactive examples → [Gallery](https://panxinmiao.github.io/myth/gallery/)
