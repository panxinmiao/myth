# Rectangular Area Lights

`RectAreaLight` emits uniform radiance from one side of a rectangular panel.
Use it for windows, softboxes and luminous strips. Its diffuse illumination and
GGX highlights respond to the panel's size and orientation, including rotation
about the emission axis.

```rust
use myth::prelude::*;

// color, radiance, width, height, range
let softbox = scene.add_light(Light::new_rect_area(
    Vec3::new(1.0, 0.82, 0.65), 8.0, 3.0, 1.5, 15.0,
));
scene.edit_node(softbox)
    .set_position(2.0, 4.0, 3.0)
    .look_at(Vec3::ZERO);
```

Python exposes the same light through a descriptor and a live node component:

```python
import myth

softbox = scene.add_light(myth.RectAreaLight(
    color=[1.0, 0.82, 0.65], intensity=8.0,
    width=3.0, height=1.5, range=15.0,
))
softbox.position = [2.0, 4.0, 3.0]
softbox.look_at([0.0, 0.0, 0.0])
softbox.light.width = 4.0
```

The Python component's `color`, `intensity`, `width`, `height` and `range` are
editable at runtime. `cast_shadows` defaults to `False`; set it to `True` to opt
into approximate main-light shadows. The `shadow` configuration is editable by
assigning back a modified snapshot.

## Shape, orientation and intensity

The emitter lies in the node's local XY plane and faces local **−Z**. Width and
height are full dimensions before the node's world transform. Parent transforms,
roll and nonuniform scaling are supported. Shear produces a parallelogram;
mirroring one in-plane axis reverses the emitting side. A degenerate panel or
nonpositive/nonfinite dimensions or range disables that light during extraction.

Intensity is linear **surface radiance**, multiplied by the linear RGB color.
Increasing area while keeping intensity constant increases total emitted power.
This value is not interchangeable with point-light intensity. The polygon
integral supplies geometric distance falloff; no additional inverse-square
factor is applied.

`range` is a finite cutoff measured from the nearest point on the transformed
panel. It smoothly fades the light toward zero at the cutoff. Cluster and camera
culling include the panel's extent as well as its range. A large panel with a
short range can illuminate a receiver near its edge even when its center is far
away.

A light component does not draw a visible panel. Create an emissive mesh for the
fixture and keep its dimensions and transform synchronized with the light.
The examples demonstrate this separation. GLB light import is not part of this
API; create the light component through Rust or Python.

## Shared direct lighting

Directional, point, spot and rectangular lights use the same light buffers and
direct-light traversal. Punctual lights evaluate a single incident direction;
rectangular lights integrate a transformed cosine distribution over the panel
using LTC. Both accumulate into the material's direct diffuse and specular terms.

The two 64 × 64 half-float LTC tables are packed into one 64 KiB uniform buffer
and interpolated in the shader. They are always available to both classic and
clustered material pipelines. A GPU-only light list therefore needs no CPU area
light to activate shading. This preserves the sampled-texture and storage-buffer
budgets of existing materials and fits WebGPU's minimum uniform binding size.

For GPU producers, use `scene_lighting_structs_wgsl()` and
`size_of::<GpuLightStorage>()` instead of a hard-coded record stride. A rectangle
uses `light_type = 3`, `area_half_width.xyz` and `area_half_height.xyz` as world
half-axes, and zero in their reserved W components. Keep both shadow indices at
`-1`. The emitter normal is `-normalize(cross(half_width, half_height))`.
Include these records in `active_local_light_count`. The existing merge pass
combines them with CPU local lights. Select `ClusteredShadingMode::ForceOn` when
the light population is GPU-only; the automatic threshold uses CPU extraction.
Also give a GPU-only scene's camera an explicit finite far plane that covers the
light field and visible receivers. With an infinite camera, the current cluster
depth estimate only observes CPU lights and otherwise falls back to a limited
depth interval; it cannot infer the extent of an injected GPU buffer.

## Material support

| Material | Area-light response |
| --- | --- |
| Metallic-roughness PBR | Lambert diffuse and isotropic GGX specular using LTC |
| Clearcoat | Separate isotropic GGX LTC coat lobe |
| Phong | Diffuse plus a GGX approximation derived from shininess |
| Anisotropy / iridescence | Base isotropic GGX response; no dedicated anisotropic or thin-film area integral |
| Sheen | Base material response; no area-light sheen lobe |
| Unlit | Unchanged; does not respond to lights |
| Native Gaussian deferred lighting | Shares the base PBR area-light evaluation |

LTC approximates the GGX BRDF; polygon horizon clipping is explicit. Transmission
continues to use the existing screen-space/environment path rather than a new
area-light BTDF integral.

## Shadows and performance

Area lights are unshadowed by default. CPU-managed main lights can opt into
center-projected approximate shadows with PCF or PCSS. At most four area shadow
cubes are allocated; GPU-generated lights do not create shadow views. See
[PCF and PCSS shadows](./soft-shadows) for configuration, budgets and the limits
of the equal-area circular penumbra approximation. Disable shadow casting on
visible fixture meshes that would cover the light's representative center.

An area light costs more to shade than a point light and can overlap more
clusters. Prefer a modest number of area key lights with punctual accent lights.
The existing finite cluster index budget still applies.

## Examples

- **Area Light Atelier** (`area_lights`): adjustable softbox dimensions,
  radiance and material roughness, with punctual and clustered comparisons.
- **GPU Area Light Pavilion** (`gpu_area_lights`): a GPU-generated panel array with
  mixed CPU lighting and a GPU-only mode.
- **Soft Shadow Gallery** (`soft_shadows`): CPU main-light PCF/PCSS comparisons,
  panel size, caster separation and approximate area shadows.

```bash
cargo run --example area_lights --features egui
cargo run --example gpu_area_lights --features egui
```

## Reference and license

Eric Heitz, Jonathan Dupuy, Stephen Hill and David Neubelt,
[*Real-Time Polygonal-Light Shading with Linearly Transformed Cosines*](https://eheitzresearch.wordpress.com/415-2/),
SIGGRAPH 2016. The bundled lookup tables come from the authors'
[reference implementation](https://github.com/selfshadow/ltc_code).
See [the redistribution notice](/third-party/ltc-LICENSE.txt).
