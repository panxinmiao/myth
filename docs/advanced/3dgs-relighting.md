# Gaussian Relighting

Gaussian captures normally preserve the lighting present during training. Myth's relighting path adds scene lighting without changing the Gaussian asset: an aligned proxy mesh receives standard PBR lighting, IBL, and shadows, and its screen-space result modulates the Gaussian layer.

This is an image-space transfer technique, not a claim that the original radiance field has been physically decomposed into material and illumination. It works best when the proxy accurately follows the visible surfaces and the desired effect is art-directed, interactive lighting.

## How the proxy boundary works

The relighting companion is an ordinary glTF/GLB mesh with normals and opaque `PhysicalMaterial` instances. It is independent of PLY, SPZ, SOG, SSOG, or MGS storage and does not become part of Gaussian paging or LOD identity.

At render time Myth:

1. Renders the tagged proxy with the Scene's standard lights, IBL, and shadows into screen-aligned linear HDR plus coverage.
2. Resolves the globally sorted Gaussian layer to linear premultiplied HDR.
3. Modulates the Gaussian result where proxy coverage exists and applies the configured background multiplier elsewhere.

The proxy is hidden from the main color pass. When relighting is disabled, has zero blend, or has no eligible proxy mesh, the render graph creates no proxy pass, target, or relighting composite variant.

## Attach a proxy

Place the proxy under the same world transform as the Gaussian node. A linear 0.5-gray material with metalness `0` and roughness `1` is neutral with the default `brightness = 2`:

```rust
let proxy = scene.instantiate(proxy_prefab.as_ref());
scene.set_gaussian_relighting_proxy_subtree(
    proxy,
    Some(GaussianRelightingProxy::new()),
);

scene.edit_gaussian_relighting_settings(|settings| {
    settings.set_enabled(true);
    settings.set_blend(1.0).unwrap();
    settings.set_brightness(2.0).unwrap();
    settings.set_background(1.0).unwrap();
    settings.set_texture_scale(0.5).unwrap();
});
```

The proxy and Gaussian must agree on position, orientation, and scale. Package transforms are the preferred way to preserve that relationship across authoring and deployment. A proxy that looks correct in isolation can still produce sliding highlights or incorrect coverage if its source basis differs from the visual asset.

## Tune quality and cost

| Setting | Meaning |
| --- | --- |
| `enabled` | Enables the relighting domain for the Scene. `false` removes its passes and textures. |
| `blend` | Crossfades between the original capture and relit result. `0` is the zero-resource path. |
| `brightness` | Scales proxy illumination before it modulates the Gaussian layer. |
| `background` | Multiplier outside proxy coverage. Keep `1` to preserve the capture there. |
| `texture_scale` | Scales the offscreen proxy target from `0.1..=1.0`; lower values reduce bandwidth and memory at the cost of edge/detail resolution. |

Start with `texture_scale = 0.5`, then inspect thin geometry and silhouette stability on the target display. Raising the scale is most useful when the proxy contains high-frequency coverage boundaries; it does not improve the Gaussian source itself.

Relighting is applied after the Gaussian layer resolves to linear HDR, so it works with resident PLY/NPZ/SPZ/SOG, Streamed SOG, and MGS sources through the same composite path. For physically coherent surrounding effects, select the `LinearLight` Gaussian compositing domain; `ReferenceEncoded` remains useful when matching the original training appearance is the priority.

## Run the example

The built-in showcase is self-contained:

```powershell
cargo run --release --example gaussian_relighting --features 3dgs-sog,gltf
```

Press `L` to compare relighting on/off, `Space` to pause moving lights, and drag to orbit.

The Native example can also validate a matched SOG or `lod-meta.json` plus a glTF/GLB proxy:

```powershell
cargo run --release --example gaussian_relighting --features 3dgs-sog,gltf -- <scene.sog-or-lod-meta.json> <proxy.glb> [source-x-orientation-degrees]
```

The external example currently expects Draco to have been removed from the proxy before loading. That is an example input constraint, not a Gaussian relighting contract.

## Authored Package admission

An authored Package `relighting` object selects the closed
`neutral-proxy-modulation-v1` profile. Its unique `relighting-proxy` GLB is
bounded and validated before the generic glTF loader sees the bytes, then the
decoded Prefab is checked again. Every reachable primitive instance must be an
indexed or non-indexed triangle closure with finite FLOAT VEC3
`POSITION`/`NORMAL`, normal length in `[0.98,1.02]`, no other vertex semantics,
and one explicit opaque single-sided Physical material. The material is exactly
linear `[0.5,0.5,0.5,1]`, metallic `0`, roughness `1`, emissive `0` within
`1e-5`, with no textures or extension payloads. Static forest, transform,
allocation, accessor, and transport limits are enforced before decode.

Successful admission exposes a typed
`GaussianRelightingProxyVerificationReceipt` on the Package binding. The
receipt counts primitive instances and verified vertices; it is an
admission-time fact, not a promise that subsequently mutable asset storage was
never edited. A non-null object is verified even when `enabled=false`, but no
authored composite, ambient, or key light is applied while disabled. Explicit
`relighting:null` may still load the proxy for inspection, returns no receipt,
and remains inactive.

`keyLight.directionToLightPackage` is a package-space unit surface-to-light
vector. Canonicalization computes length in `f64`; values inside the outer
`[0.999,1.001]` shell are accepted. Values already within `f32::EPSILON` of
unit length keep their bits except `-0` becomes `+0`; all others are normalized
once in `f64` and rounded to `f32`. This makes canonical Package round trips
bitwise idempotent.

## Failure behavior and current scope

- Gaussian Package input is current-only schema `0.11`. Its top-level `relighting` member is
  required and nullable: `null` keeps authored relighting inactive, while an object must satisfy
  the complete typed contract. Earlier Package schemas must be repackaged; the runtime has no
  legacy reader or inferred fallback.
- A missing, still-loading, or empty proxy leaves the Gaussian image unchanged.
- Only eligible opaque Physical meshes contribute to the proxy target.
- Relighting settings are currently scoped to one Scene/main view. Multi-camera and XR policies are not inferred automatically.
- Proxy/visual pairing is explicit unless a Gaussian Package provides the relationship; the runtime does not guess from filenames.
- The proxy is a separate CPU-direct supplemental draw domain. Use `GpuDrivenMode::Auto` or `Off` in production. Combining `GpuDrivenMode::Required` with a hidden shadow-casting proxy reports the unsupported shadow domain instead of silently dropping it.

## Related documentation

- Gaussian composition and source loading → [3D Gaussian Splatting in Myth](/advanced/3dgs-integration)
- Package companions and transforms → [Publish a Gaussian Package](https://panxinmiao.github.io/myth-gaussian-toolchain/guide/publish-package)
- Render-pass placement → [Render Paths & Frame Composer](/architecture/rendering-pipeline)
