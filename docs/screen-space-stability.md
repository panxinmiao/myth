# Screen-space stability follow-up

This implementation verifies and addresses the correctness findings against
`54d64da2`. The earlier TAA HDR, motion and alpha-coverage fixes remain in place.

The SSGI lighting and denoising model below was later superseded by the
[SSGI reference restoration](ssgi-reference-restoration.md). Its coordinate,
motion and history correctness fixes remain applicable.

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

Depth caching also needs to distinguish cached opaque depth from downstream
depth writes: world markers or depth-writing transparency can modify the same
physical texture. Pipeline identity or scene topology alone is not a valid
content key. Geometry data, skin/morph pose, alpha coverage uniforms and their
texture/image contents all participate in invalidation. The existing
successful-submit cache publication mechanism is suitable, but it does not
provide these content dependencies by itself.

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

## TAA history-depth arithmetic

History-depth rejection tests up to four unfiltered depth samples on the same
previous-camera ray. Reconstructing a world position and taking a vector
distance for each sample is redundant. With homogeneous position
`q(z) = A + B*z`, where `A = inverse_previous_VP * (ndc.x, ndc.y, 0, 1)` and
`B` is the depth column of `inverse_previous_VP`, the distance between predicted
depth `p` and depth `z` is:

```text
length(B.xyz*A.w - A.xyz*B.w) * abs(z-p) / (w(z)*w(p))
```

The common ray factor cancels from the relative rejection tolerance and the
two-sided half-float quantization allowance. Only the absolute 0.001-world-unit
minimum needs that factor. The normal path therefore computes it once and
compares scalar depths for each history tap. This preserves the off-axis ray
metric and supports perspective and orthographic projection with the existing
uniform layout. If the original homogeneous-denominator clamp would activate,
or the ray is degenerate, the original position/distance path remains available.

This is an algebraic equivalence, not a promise of bitwise-identical floating
point decisions exactly on a rejection boundary. Removing subtraction between
reconstructed world positions also reduces sensitivity to large translations;
it cannot recover precision already lost in the supplied inverse matrix.

The GPU differential regression compares the frozen `fdec82a0` implementation
and the production helper using half-float predictions and full-float history
depths. All 510 samples away from the boundary agree with both the old code
and a double-precision geometry reference. Deliberately probing the threshold
produces 168 differences among 610 nearby samples, at most `1.39e-5` of the
tolerance from the ideal boundary on the tested GPU. Separate tests check the
absolute world-distance floor, both homogeneous-clamp entry points, and camera
translation of `1e7` units. In that large-world fixture the old perspective
path wrongly accepts a different surface; the new path rejects it, matching
the double-precision reference with a wide margin.

An opt-in benchmark times the complete production `fs_main`, replacing only
the depth helper for the old arm. It uses GPU pass timestamps, patterned HDR
inputs, production Rgba16Float output, 32 warmup pairs and 64 alternating
AB/BA sample pairs. Input generation, shader compilation, diagnostic passes
and readback are outside the timing interval. The diagnostic independently
checks actual history acceptance and compares both output images.

```powershell
$env:MYTH_TAA_BENCH_4K = '1' # optional; default is 1920x1080 only
cargo test -p myth_render --lib taa_depth_full_pass_gpu_benchmark -- --ignored --nocapture --test-threads=1
```

Two local runs on 2026-09-21 used a GeForce GTX 1080 Ti, Vulkan, NVIDIA driver
581.57. Representative second-run 1080p medians:

| Projection / history workload | Old TAA pass | New TAA pass | Change |
| --- | ---: | ---: | ---: |
| Perspective / accepting | 0.4792 ms | 0.4721 ms | -1.50% |
| Perspective / mixed | 0.4669 ms | 0.4572 ms | -2.08% |
| Orthographic / accepting | 0.4792 ms | 0.4721 ms | -1.50% |
| Orthographic / mixed | 0.4669 ms | 0.4567 ms | -2.19% |

Per-pair median improvements are 1.70-2.19% at 1080p, with the p10-p90 ranges
also favoring the new path. At 4K, second-run medians improve about 1.2-2.3%,
but several paired p10-p90 ranges cross zero; the larger first-run 5.32%
perspective result is not a reliable speedup claim. These measurements are
isolated TAA workloads on one GPU, not `ssr_showroom` frame-time measurements.

Across both runs, all sixteen full-output comparisons have zero difference,
and the history acceptance masks match pixel for pixel. Actual acceptance is
99.90/99.95% for the accepting fixtures and 50.53/50.74% for the mixed fixtures
at 1080p/4K. The benchmark adds no shipping flags, passes, buffers or textures;
unsupported timestamp adapters explicitly skip this optional measurement.

Follow-up verification passed all 674 renderer library tests and seven regular
headless integration tests, including SSR yaw/orbit contour motion, temporal
feature transitions, CPU/GPU submission parity, alpha-mask depth and post-TAA
transparent coverage. The optional TAA benchmark was run separately twice;
the longer SSR image diagnostic remains available for targeted investigation.

## SSGI continuous reach and shared Hi-Z hit refinement

SSGI now shares SSR's homogeneous frustum clipping. A ray's visible segment
is retained when its requested endpoint leaves the screen, including the
jittered border and perspective/orthographic near and far planes. Lighting
uses the continuous intersection for bilinear radiance sampling; depth and
normal validation still use the discrete hit texel.

The shared Hi-Z refinement also validates its final right endpoint. Previously,
five midpoint probes could all precede a valid intersection in the last 1/32
of the candidate interval. That discarded the hit. A candidate ending in a
depth hole or outside the thickness allowance is rejected using its own depth,
and traversal continues so it can reach a later valid surface.

A GPU regression renders the production SSGI raw fragment entry point against
analytic planes and a linear radiance ramp. Before this change, extending the
same ray from 1.84 to 1.88 or 40 world units erased a visible hit. A 41-position
subpixel sweep also showed texel-sized color steps and one missed intersection.
After the fix all 41 positions hit, maximum radiance error is 0.03072 pixels
and maximum step is 0.09375 pixels (the intended motion is 0.05 pixels).
The depth-hole fixture remains empty; a further plane behind the hole is found.

Validation on 2026-09-22 passed the raw SSGI behavioral regression, existing
SSGI reprojection/variance/filter tests, SSR continuous-frustum-clipping tests,
and the Hi-Z odd-viewport last-row regression. These synthetic checks establish
the specific correctness fixes; complete example performance is recorded
separately by the screen-space benchmark.

## SSR material normals and receiver geometry

SSR now traces and evaluates the base reflection lobe using the evaluated PBR
shading normal, including its normal map. The geometric prepass normal still
controls ray-origin bias, the receiver depth plane and occlusion validation.
The two octahedral world-normal coordinates occupy the existing total-specular
and indirect-specular HDR alpha channels. RGB lighting, the SSS specular bus,
and the five-target/32-byte opaque attachment layout retain their contracts.
Generic materials that do not supply a PBR reflection write an invalid normal.

Temporal history retains both geometric and shading orientation. Surface
history rejects changed material normals; reflection history validates its
previous shading orientation independently of the receiver's geometric plane.
Spatial filtering and half-resolution reconstruction also compare shading
normals to avoid mixing reflections across a normal-map boundary.

The third SSR history texture now stores virtual depth, two shading-normal
coordinates and validity in RGBA16Float. Compared with its old R16Float format,
the two history banks add 6 bytes per trace pixel per bank: about 5.93 MiB at
half-resolution 1080p, or 23.73 MiB at half-resolution 4K. No additional opaque
MRT is allocated. SSR and SSGI continue to use the existing capability gate
that disables them while MSAA is active; returning to single-sample rendering
rebuilds their material outputs and temporal state.

When shading and geometry normals differ, mirroring the hit around the shading
plane through the current receiver predicts the wrong camera motion: that
plane's offset changes as the reflection moves across the real surface. The
glossy path now solves for the specular receiver on the geometric plane in both
frames, then constructs each virtual point there. Perspective cameras use a
stable scalar quadratic solution; orthographic cameras intersect the reflected
parallel direction with the plane. Numerically aligned normals use the simpler
mirror construction. Invalid or nearly tangent configurations reject history.

An independent double-precision ray-shooting oracle exposes a 4.3393-pixel
motion error in the old construction at a 1080p projection. The production GPU
helper now differs from that oracle by 0.000131 pixels in the same case. Further
GPU cases cover finite/infinite perspective, orthographic projection, rotated
planes, equal path lengths, near alignment and invalid surfaces. This is exact
for the local planar, constant-normal mirror model; curved surfaces, rapidly
varying normal maps and stochastic rough reflections still use a local
approximation guarded by history validation.

The actual PBR renderer regression uses a centered emitter and oppositely
tilted normal maps. At 192 pixels, the reflected horizontal centroids change
from an identical 96.01 for all maps before the fix to approximately
103.27 / 95.81 / 88.60 for negative / flat / positive tilt. It also covers TAA
and returning from MSAA. Existing camera-motion tests continue to pass: the
640-pixel yaw residual step RMS is 0.1940 pixels, versus 0.1981 after the prior
stability correction. These values measure the controlled fixtures, rather
than predicting every scene's appearance.

Verification passed 679 renderer library tests and eight regular headless
integration tests. This includes the normal-map cases, SSR yaw/orbit,
CPU/GPU rendering with SSR/SSSS/TAA attachment transitions, temporal feature
changes, MASK depth, and transparent coverage after TAA. Full-scene GPU cost
and the independent Feature-ID optimization are documented in
[`screen-space-benchmark.md`](screen-space-benchmark.md).
The renderer also passed `cargo check` with `3dgs,debug_view,rdg_bench_support`;
changed Rust files passed rustfmt. Independent review found no blocking contract
issue in the PBR carriers, SSS/shadow consumers or history publication.

## Reusing current SSR shading data

The temporal pass copies the original two binary16 normal coordinates into its
existing current-frame history output. Spatial filtering and the neighbouring
samples used by merge now read this local trace-resolution cache, replacing two
full-resolution HDR texture loads per sample with one cache load. Merge still
uses the actual full-resolution material normal for its centre pixel. The
representative pixel, validity check and normal decoding remain consistent
across these passes; no texture, render pass or allocation is added.

Trace also computes the three scalar BRDF cosines before Hi-Z traversal, so the
later BRDF evaluation no longer needs the half-vector and view/normal vectors
to remain live across the traversal. The inputs, sampling sequence and quality
settings are unchanged; the benchmark reports the measured pass cost rather
than assuming a particular driver register allocation.

The cache change passed the existing 16 SSR GPU checks and all eight regular
headless integration tests, including actual normal-map rendering, camera
yaw/orbit, SSR/SSSS attachment transitions and TAA coverage. Normal-map reflection
centroids and the controlled yaw residual remained unchanged. The optional
renderer feature combination also passed compilation. Complete-scene A/B costs
and final-image comparisons are recorded in the benchmark document above.

The subsequent Cornell shadow-noise investigation corrected SSGI's mixed
linear/logarithmic variance domain and recalibrated its spatial thresholds.
See [`ssgi-noise-followup.md`](ssgi-noise-followup.md) for the old-branch
comparison, production GPU statistical regression, remaining low-frequency
variation and independently measured depth-reuse optimization.
