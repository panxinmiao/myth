# PCF and PCSS Shadows

Each CPU-managed light chooses its own shadow filter. `ShadowFilter::Pcf` is the
default and uses fixed-footprint PCF filtering. `ShadowFilter::Pcss`
searches for blockers, estimates the penumbra from their distance, and filters
with a variable radius. Nearby contact shadows stay sharper while separated
objects cast softer shadows. Both modes share the same shadow maps and can
coexist in one scene.

```rust
use myth::prelude::*;
use myth::scene::light::{ShadowConfig, ShadowFilter};

let mut light = Light::new_rect_area(Vec3::ONE, 8.0, 2.0, 1.0, 15.0);
light.cast_shadows = true;
light.shadow = Some(ShadowConfig {
    filter: ShadowFilter::Pcss,
    ..ShadowConfig::for_rect_area()
});
let panel = scene.add_light(light);
scene.edit_node(panel).set_position(2.0, 4.0, 3.0).look_at(Vec3::ZERO);
```

Caster meshes must enable `cast_shadows`, and receiving meshes must enable
`receive_shadows`. A visible emissive fixture mesh is separate from the light;
disable its shadow casting if it would cover the light's representative center.

## Light shape and softness

| Light | PCSS source size | Shadow projection |
| --- | --- | --- |
| Directional | `angular_radius`, in radians | Existing cascaded orthographic maps |
| Spot | `light_radius`, in world units | Existing perspective map |
| Point | `light_radius`, in world units | Existing six-face cube map |
| RectArea | Equal-area circular radius derived from the transformed panel | Six-face cube centered on the panel |

Point and spot softness is an effective shadow-source size. It does not change
their punctual illumination or specular highlights. For RectArea, changing
width, height or the node transform changes the shadow source size as well as
the LTC illumination. `light_radius` does not override the area panel size.

PCSS uses distances reconstructed from the actual shadow projection. Cube
sampling operates in world directions, with receiver-plane depth correction;
directional cascades use world-scale softness rather than a fixed UV radius.
The sampling pattern is deterministic and does not require temporal history.

Both filters use the geometric receiver normal and correct comparison depth
at each sample and across its hardware filtering footprint. This prevents a
sloped receiver from treating itself as a blocker. Normal maps still affect
surface lighting without changing the shadow receiver plane. 2D PCF retains
its fixed 17-point kernel; Point/RectArea cube PCF uses 17 direction samples
within about two face-center texels, independent of emitter size.

PCSS retains a minimum one-texel filtering radius to antialias sub-texel contact
penumbrae. This reconstruction footprint shrinks with higher resolution and
does not represent an additional physical emitter size. More samples cannot
recover a thin caster's silhouette when it spans only a few shadow texels.

## Area main-light approximation

Area shadows are **optional and approximate**. Constructors leave
`cast_shadows = false`; `ShadowConfig::for_rect_area()` uses PCF and 512 pixels
per cube face. Opt into PCSS as shown above.

The center cube covers grazing directions without restricting the light to a
spot cone. Its far plane includes both the illumination range and the panel's
maximum half diagonal, so receivers near a large panel's edge remain covered.
Visibility multiplies the integrated LTC contribution. It cannot reproduce the
exact rectangular penumbra or correctly remove only part of a reflected panel
when the panel is partially occluded. Nearby fixtures and very large panels
are particularly sensitive to this center-projection approximation.

At most **four CPU RectArea lights** receive shadow cubes per frame. Selection
uses stable light IDs; excess area lights still illuminate without shadows.
This is a budget for a few main lights, not automatic shadow scheduling for a
GPU-generated light field. GPU-injected light records do not create shadow
views or reserve shadow-map slots.

## Quality and cost

| `ShadowConfig` field | Default | Meaning |
| --- | --- | --- |
| `filter` | `Pcf` | Per-light filter selection |
| `light_radius` | `0.1` | Point/spot effective world radius |
| `angular_radius` | `0.00465` | Directional angular radius, radians |
| `blocker_samples` | `16` | Blocker-search positions, clamped to 1–64 |
| `filter_samples` | `32` | Comparison-filter positions, clamped to 1–64 |
| `max_filter_radius` | `32` | Search/filter radius cap in 2D texels or cube-face-center texel units, clamped to 1–64 |

2D blocker searches inspect four neighboring raw depths with weighted blocker
statistics; cube searches gather four raw depth values per position. Raising the
budgets reduces sampling artifacts but increases per-pixel cost. The radius
cap bounds work and sampling extent; very broad shadows may reach this cap.
Cube filtering uses an angular radius calibrated at a face center; its texel
footprint varies toward face edges and corners. PCF ignores the PCSS size and sampling controls. Zero source radius falls back
to PCF. Existing `bias`, `normal_bias`, resolution and cascade controls apply.

Shadow generation has its own cost: one area light renders six depth views.
The current cube array uses the largest requested cube resolution for all its
lights, so a high-resolution point light can also increase area-light memory.
Clustered shading reduces light evaluation work, not depth-map generation.
Start with one or two area main lights and keep accent lights unshadowed.

## Python

```python
panel = scene.add_light(myth.RectAreaLight(
    intensity=8.0, width=2.0, height=1.0, range=15.0,
    cast_shadows=True,
    shadow=myth.ShadowConfig(filter=myth.ShadowFilter.PCSS, map_size=512),
))
config = panel.light.shadow
config.filter_samples = 48
panel.light.shadow = config
```

`shadow` returns a configuration snapshot; assign it back after editing.
Assigning `None` resets the configuration to the light kind's defaults. Disable
shadows with `cast_shadows = False`. The same API applies to all four light kinds.

## Example and reference

Run `cargo run --example soft_shadows` for the Soft Shadow Gallery. It compares
area, spot and directional main lights, PCF/PCSS, emitter size, caster height and
clustered rendering.

The default High preset uses 1024 pixels per area cube face, 2048 pixels for
spot/directional lights, 32 blocker-search positions and 64 filtering positions.
Standard halves the resolutions and sampling budgets. The sun uses four
uniformly split cascades. These presets belong to the example and do not change
the engine's default budgets.

The algorithm follows the blocker-search, penumbra-estimation and filtering
stages described in NVIDIA's [PCSS paper](https://developer.download.nvidia.com/shaderlibrary/docs/shadow_PCSS.pdf).
