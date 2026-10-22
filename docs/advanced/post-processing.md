# Post-Processing & Screen-Space FX

Myth's `HighFidelity` render path includes a full suite of modern post-processing and screen-space effects. Enabled effects add their passes to the Render Graph; disabled effects are normally omitted while the frame graph is built. DPE can additionally remove declared branches that neither reach a terminal output nor carry an explicit side effect.

Most post-processing effects hang off `scene` and can be configured at init time or at runtime.

::: warning Prerequisite
Except for selection outlines, post-processing effects on this page depend on `RenderPath::HighFidelity`. Make sure you selected the high-fidelity render path when creating the `App` — see [Render Paths & Frame Composer](/architecture/rendering-pipeline).
:::

## 1. Bloom

Bloom extracts bright regions of the image and bleeds them outward to create a glow. It works best with emissive PBR materials:

```rust
scene.bloom.set_enabled(true);
scene.bloom.set_strength(0.04);        // strength
scene.bloom.set_radius(0.005);         // bleed radius
scene.bloom.set_karis_average(true);   // Karis average, suppresses fireflies
```

Bloom uses a classic multi-level downsample / upsample pyramid (see the topology in [Render Graph](/architecture/render-graph)), balancing quality and performance.

## 2. SSAO (Screen-Space Ambient Occlusion)

SSAO adds soft darkening to geometry crevices and contact regions, significantly improving the sense of volume and realism:

```rust
scene.ssao.enabled = true;
```

SSAO reuses the depth and normal buffers produced by the Pre Pass, and is blurred before use to remove noise.

## 3. SSR (Screen-Space Reflections)

SSR traces rays in screen space to provide real-time reflections for wet floors, polished metal, and similar surfaces:

```rust
scene.ssr.set_enabled(true);
scene.ssr.set_quality(SsrQuality::Ultra); // Low / Medium / High / Ultra
scene.ssr.set_thickness(0.01);            // thickness threshold, affects intersection
```

::: tip Quality vs Performance
SSR offers multiple quality presets. `Ultra` chases the highest visual fidelity, while `Low` keeps things smooth on constrained platforms like mobile. You can switch at runtime.
:::

## 4. SSGI (Screen-Space Global Illumination)

SSGI approximates indirect lighting (light bounces) in screen space, letting colors bleed between objects (color bleeding) and greatly enhancing realism:

```rust
scene.ssgi.set_enabled(true);
scene.ssgi.set_quality(SsgiQuality::Ultra);
```

## 5. SSSS (Screen-Space Subsurface Scattering)

SSSS simulates light scattering inside translucent materials like skin, wax, and marble — critical for character skin rendering. It depends on Pre Pass normals and Feature ID, performing horizontal / vertical blur passes after opaque shading.

```rust
scene.ssss.set_enabled(true);
```

## 6. Anti-Aliasing: TAA / FXAA / MSAA

The engine provides multiple anti-aliasing options:

| Method | Characteristics |
| :--- | :--- |
| **TAA** (Temporal) | Uses history frames + velocity buffer for the highest quality while suppressing high-frequency flicker; paired with CAS sharpening to restore clarity |
| **FXAA** (Fast Approximate) | Single-frame post-process, extremely cheap, used as a final edge smoothing |
| **MSAA** (Multi-Sample) | Hardware-level geometric edge anti-aliasing |

TAA is the recommended method for the high-fidelity path. It reads/writes history color/depth buffers in its resolve stage and reprojects via the velocity buffer.

## 7. HDR, Tone Mapping & Color Grading

The entire pipeline runs in **HDR linear color space**. Before final output, the Tone Mapping stage compresses the high dynamic range into the display's presentable range and applies color grading. This ensures HDR effects like Bloom, emissive, and transmission blend in a physically correct way.

## 8. Selection outlines

Selection outlines work on both `HighFidelity` and `BasicForward`, and are disabled by default. Supply node roots; their visible mesh descendants form one silhouette without modifying materials.

```rust
scene.outline.enabled = true;
scene.outline.targets = vec![device_root]; // NodeHandle subtree roots
scene.outline.color = [1.0, 0.35, 0.025, 1.0]; // linear LDR RGBA
scene.outline.width = 3.0; // physical output pixels, clamped to 1..6
scene.outline.targets.clear(); // remove selection
```

`Outline_Selected_Depth` rasterizes selected meshes with an unjittered, single-sample camera. `Outline_Composite` expands the complete group silhouette and checks matched scene depth for visible-only occlusion. It runs after tone mapping and before FXAA on HighFidelity, or before Present on BasicForward. Outlines stay out of bloom and TAA history; markers and UI remain later overlays.

The mask reuses depth-prepass transforms, skinning, morphs and alpha testing. This first version supports opaque and alpha-cutout meshes; blended/transmissive materials, Gaussian splats and custom procedural draws are outside its mask domain. All targets share one color and have no seams between adjacent selected meshes. `depth_bias` is a reverse-Z device-depth tolerance, defaulting to `0.00001`.

Disabled or empty drawable selections declare no outline passes or transient textures. An active selection adds a selected-geometry depth raster and color composite. TAA and BasicForward can require additional matched output-depth rasterization. Cached pipelines and pool backing retain the renderer's normal lifetime; measure cost on the target device and resolution.

## Performance Philosophy

Thanks to the SSA Render Graph, these effects are **pay-as-you-go**:

- Turn off an effect → the composer normally omits its passes; DPE additionally removes already-declared work that only serves an unreachable branch and has no explicit side effect.
- Compatible transient textures with non-overlapping lifetimes may reuse pooled backing, reducing peak transient VRAM.

Disabled feature passes receive no transient materialization, preparation, or command recording. Shared frame setup still runs; initialized pipelines may remain cached for the renderer's lifetime, while pooled allocations and temporal resources follow their own retention windows. Disabling an effect is not immediate memory reclamation. See [Render Graph](/architecture/render-graph).

## Next Steps

- Want to insert fully custom post-processing? → [Custom Shaders & Post FX](/advanced/custom-shader)
- Configure emissive materials → [PBR Materials](/advanced/pbr-materials)
