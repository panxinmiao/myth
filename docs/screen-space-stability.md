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
benefit. Deformation caching, tile work lists, probes, TAAU, fog and cinematic
depth of field remain separate follow-ups. Reflection reprojection and SSGI
variance propagation are implemented in the follow-up below.

## Moving mirror reflections and downstream TAA

Low-roughness SSR now tracks the reflected hit's virtual image across the
receiver's local tangent plane. Both hit and receiver motion are used. The
current and previous virtual points are projected separately, so stochastic
GGX directions and ray-origin bias cannot invent motion in a static scene.
Surface reprojection remains useful at higher roughness; between roughness
0.1 and 0.3 the two validated history colors are blended.

History stores an additional R16Float log virtual depth. Mirror candidates
validate both virtual depth and the previous receiver plane at the candidate
pixel, rather than comparing a different floor pixel with the receiver's own
motion depth. The previous receiver normal is recovered from validated
history metadata so a rotating plane does not reuse its current normal in
the previous frame. A current hit without valid previous hit or receiver data
rejects sharp-reflection history.

TAA otherwise applies receiver motion again to the already denoised reflection.
SSR merge estimates a reactive weight from virtual/surface motion disagreement,
low roughness and the fraction of color replaced by SSR. It passes that weight
in HDR alpha only when the immediately following TAA resolve is enabled. A
reflection filled by temporal/spatial SSR still receives a conservative mask
when its current trace misses or its nearest upsample representative does not
match the surface. TAA
dilates it with existing 3x3 color reads, reduces incompatible history, and
reconstructs reactive current color on the fixed output grid using
`output_uv + current_jitter * (0.5, -0.5)`. It restores output alpha to one,
including on early exits. This is an explicit
producer/consumer flag; ordinary color alpha never activates it. There is no
extra full-resolution mask or fullscreen pass.

This local-plane approximation does not recover offscreen or hidden geometry,
and curved surfaces can still reject history. SSR still has finite depth/ray
precision, disocclusion and stochastic sampling noise. The reactive blend also
trades some TAA accumulation for responsiveness on moving sharp reflections.
It does not imply perfect temporal stability on all materials or scenes.

At 1920x1080 with half-resolution SSR, the extra virtual-depth history banks
cost about 1.98 MiB, and the temporary RGBA16Float motion/depth target about
3.96 MiB. Full-resolution SSR costs four times as much. Previous receiver-normal
validation also adds metadata reads on sharp reflections. GPU time has not
been benchmarked.

## SSGI temporal moments and spatial variance

SSGI now keeps first and second log-luminance moments in a separate RG32Float
history, committed atomically with indirect color and geometry metadata. Alpha
tracks effective sample count (the inverse sum of squared temporal weights),
so the variance estimate remains meaningful under exponential accumulation.
When fewer than four effective samples are available, a depth/normal-validated
5x5 neighborhood supplies a fading spatial variance fallback.

Each A-trous level writes variance using squared normalized filter weights;
the next level consumes that result rather than repeatedly using unfiltered
variance. No additional fullscreen passes are introduced. At 1920x1080 the two
half-resolution RG32Float history banks add about 7.91 MiB. Each A-trous level
adds a temporary R16Float variance target of about 0.99 MiB; nonoverlapping
lifetimes can be reused by RDG. These are storage/traffic costs, not measured
frame-time improvements.

## Regression

```text
cargo test -p myth_render --lib -- --test-threads=1
cargo test --test screen_space_headless --test screen_space_gpu_headless --test taa_headless --test ssr_motion_headless -- --test-threads=1
cargo check -p myth_render --features 3dgs,debug_view,rdg_bench_support
```

GPU tests execute production shader code for Hi-Z edge coverage, projection
depth, surface sampling and history validation. Full-engine tests cover effect
transitions, camera switching, odd resizing, dense CPU/GPU opaque submission
and post-TAA transparent coverage.
Visual acceptance should additionally include metal mirrors, direct highlights,
moving colored emitters, thin foreground geometry and camera rotation in the
application's representative scenes.

The moving-mirror GPU regression uses a 160x160 planar metal floor, a stationary
emissive bar and a slow camera orbit in both directions. It measures directional
centroid lag and RMS position error after warmup, both with and without TAA.
The thresholds catch both receiver-only SSR history and a TAA pass that
reintroduces that lag. Measurements on the local GPU before and after this
first reprojection follow-up (pixels at 160x160):

| Configuration | Directional lag before | Directional lag after | RMS before | RMS after |
| --- | ---: | ---: | ---: | ---: |
| SSR | 0.6542 | 0.3028 | 0.8177 | 0.4733 |
| SSR + TAA | 1.4993 | 0.3216 | 1.5654 | 0.5092 |

This controlled fixture supplements visual testing of `ssr_showroom`; its
pixel measurements are not claims about all scenes or other resolutions.

Production-shader GPU regressions also cover TAA mask opt-in/dilation/alpha
restoration, temporal luminance changes despite a flat current neighborhood,
geometry rejection in short SSGI history, and two actual A-trous levels whose
variance progresses from 4 to 0.5625 to 0.07910156 for the known kernel.

The first reprojection follow-up was validated locally on 2026-09-21: all 667 `myth_render` library tests and all six
root headless integration tests above passed. The renderer also passed
`cargo check` with `3dgs,debug_view,rdg_bench_support`, and `ssr_showroom` passed
with `debug_view`. Changed Rust files passed rustfmt; the diff has no whitespace
errors. Interactive visual acceptance and GPU frame-time benchmarking remain
separate from these automated checks.

## Residual contour jitter during camera yaw

A subsequent report identified whole reflected contours jumping despite the
lower average lag. A new regression subtracts the analytic virtual-image
motion and measures first/second frame differences, rather than only average
centroid lag. It covers fixed-position yaw and orbit, High/Ultra, 160/640 pixels,
and the showroom's low roughness, thickness, spatial filtering and sharpening.

The main measured cause was the reactive TAA path exposing raw raster jitter.
After reducing receiver history, current color was still read directly from
the jittered raster. At 640 pixels the horizontal residual followed 86.4% of
the Halton displacement, with correlation 0.9835. Reactive current color is now
reconstructed at the fixed output coordinate before every early-return path
and before blending. The existing 3x3 loads provide both clipping statistics
and mask dilation; reconstruction adds one bilinear sample in reactive regions.
Pixels without the SSR contract keep their existing TAA sampling behavior.

Additional spatial discontinuities were removed:

- Hi-Z retains both the hit depth texel center (`uv`) and a continuous ray
  intersection (`ray_uv`). SSR uses the latter for bilinear radiance sampling;
  depth, normals and motion continue using their common texel representative.
- SSR ray endpoints share the same biased origin. Continuous homogeneous
  clipping against the jittered view frustum replaces repeatedly halving ray
  length when an endpoint leaves the screen. GPU tests cover perspective and
  orthographic near/far planes, screen edges and direction perturbations.
- Prepass normals use RGBA16Float with the same packed view-space/alpha contract.
  This reduces direction quantization, adding 4 bytes per normal-buffer pixel
  (about 7.91 MiB at 1080p). A separate grazing-reflection GPU precision test
  measures 2.10-pixel maximum error versus 10.56 pixels for RGBA8 at its specified
  1080p/60-degree projection. This is an independent precision improvement:
  changing normal format alone did **not** fix the yaw fixture's Halton jitter.

Measured frame-to-frame position residual RMS (pixels, with TAA):

| Motion / quality / size | Before this correction | Final |
| --- | ---: | ---: |
| Yaw / Ultra / 160 | 0.6211 | 0.2163 |
| Orbit / Ultra / 160 | 0.5803 | 0.2464 |
| Yaw / High / 160 | 0.6489 | 0.2501 |
| Orbit / High / 160 | 0.5825 | 0.2609 |
| Yaw / Ultra / 640 | 0.5582 | 0.1981 |

At 640 pixels, second-order residual RMS falls from 1.0402 to 0.3418 pixels;
Halton X gain falls from 0.864 to -0.0242. These are controlled geometric motion
measurements, not a claim that all SSR noise or occlusion limitations disappear.
Bilinear reconstruction changes edge filtering: display-space red totals in
these fixtures decrease 2.8-8.6%, while thresholded bright area changes -4.1%
to +2.0%. These totals are not physical radiance measurements.

The regular `ssr_motion_headless` tests now reject both excess lag and reflected
contours following Halton jitter. An ignored diagnostic additionally writes
CSV metrics and worst-frame PNGs under `target/ssr-jitter`:

```text
cargo test --test ssr_motion_headless -- --include-ignored --nocapture
```

Final verification: 670 renderer library tests, seven regular root headless
integration tests and the complete diagnostic matrix passed. Renderer checks
also pass with `3dgs,debug_view,rdg_bench_support`. Interactive acceptance of
`ssr_showroom` and representative GPU frame-time measurements remain separate
from these automated checks.
