# Screen-space stability follow-up

This implementation verifies and addresses the correctness findings against
`54d64da2`. The earlier TAA HDR, motion and alpha-coverage fixes remain in place.

## Material and lighting contract

SSR consumes evaluated PBR F0/F90, including metalness, IOR, specular maps and
base-layer attenuation. It no longer recovers metal color from diffuse or gates
tracing on previously computed lighting. The total-specular output remains
available to SSS; a separate base-layer indirect-specular output identifies the
energy SSR may replace. Direct highlights, clearcoat and sheen remain in the
scene color. SSR intensity controls the new reflection contribution.

The extra reflection MRTs are `Rgba8Unorm` reflectance (4 bytes/pixel, normalized
8-bit F0/F90 precision) and `Rgba16Float` indirect specular (8 bytes/pixel).
With all opaque outputs active the attachment cost is 32 bytes/sample, within
the standard device limit. These outputs exist only while SSR is enabled.
SSR still uses the prepass geometry normal; normal-mapped shading directions
are a separate quality extension.

SSGI reads current pre-SSGI scene color at a current-depth hit. Only indirect
illumination is accumulated, and its independent full-resolution source history
and duplicate merge attachment are removed. This is a single screen-space
bounce without the old approximate feedback multi-bounce. A miss contributes
zero additional GI: environment lighting is already in the base render.
The legacy fallback environment weight setting is retained for source
compatibility but does not change the single-bounce result.

## Coordinates and histories

- Raw depth, normals, material outputs and motion refer to the current jittered
  raster grid. Reconstructing a view position removes jitter exactly once.
- Motion RG is current-minus-previous unjittered UV. B is predicted previous NDC
  depth; A marks a valid previous surface projection. History validation uses
  the previous committed projection and world-space normals.
- SSR uses a fixed top-left representative in each 2x2 cell. Every stage reads
  depth, normal, material and motion from that same pixel. Full-to-half history
  coordinates include the representative's sampling offset.
- SSGI uses a shared 2x2 sampling phase across trace, temporal, spatial and merge.
  History lookup converts into the previous phase. Odd viewport dimensions use
  ceiling division and retain the last row/column.
- Random sequences use each scene/camera's successful-submit temporal serial,
  independent of paused scene time and other views. Failed attempts do not
  advance camera state or effect histories.
- Invalid bilateral neighborhoods retain base lighting instead of sampling
  rejected foreground/background reflections or GI as a fallback.

Shared depth conversion uses inverse projection coefficients. It supports
orthographic, finite perspective and infinite reverse-Z projections without
clipping far geometry to `near / 0.0001`.

## Hi-Z coordinates

Hi-Z uses power-of-two pixel cells. Its base extent is padded to the coarsest
cell alignment, with empty reverse-Z depth in the padding; reduction dispatch
uses actual mip extents. For 1920x1080 the base extent is 1920x1152. Traversal
continues to reject positions outside the original viewport, including correct
handling of the last pixel center.

Custom consumers must not assume `textureDimensions(scene_hiz, 0)` equals the
viewport. Use integer viewport pixels shifted by mip, or multiply viewport UV
by `viewport / padded_extent` before normalized Hi-Z sampling. The blackboard
publishes Hi-Z only when it corresponds to the exact published depth version.

## Cost reductions and remaining work

Empty single-sample transparency is skipped, post-TAA depth is demand driven,
and CAS removes the otherwise necessary TAA color isolation copy. See
[TAA stability](taa-stability.md) for custom-hook depth requirements.

The removal of source history reduces SSGI storage and merge bandwidth. SSR's
new material outputs add bandwidth. These are structural changes, not a claim
of lower total GPU frame time; measure representative scenes before choosing
quality presets.

Depth caching needs complete geometry/pose/coverage invalidation and measured
benefit. Deformation caching, tile work lists, hit-distance reflection
reprojection, temporal luminance moments with propagated A-trous variance,
probes, TAAU, fog and cinematic depth of field remain separate follow-ups.
They are design/quality proposals rather than correctness fixes in this patch.

## Regression

```text
cargo test -p myth_render --lib -- --test-threads=1
cargo test --test screen_space_headless --test screen_space_gpu_headless --test taa_headless -- --test-threads=1
cargo check -p myth_render --features 3dgs,debug_view,rdg_bench_support
```

GPU tests execute production shader code for Hi-Z edge coverage, projection
depth, surface sampling and history validation. Full-engine tests cover effect
transitions, camera switching, odd resizing, dense CPU/GPU opaque submission
and post-TAA transparent coverage.
Visual acceptance should additionally include metal mirrors, direct highlights,
moving colored emitters, thin foreground geometry and camera rotation in the
application's representative scenes.
