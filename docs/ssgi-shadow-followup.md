# SSGI tall-box shadow diagnosis

Three isolated experiments against `b43d6433` identify the old ray-endpoint
selection as a substantial cause of the remaining Cornell tall-box difference
from `gaussian-runtime` (`1a662cf6`). Restoring that endpoint strategy brings
both brightness and temporal variation closer to the old branch. Bypassing
source-history reprojection makes almost no difference in this static scene;
disabling temporal jitter compensation makes stability worse.

These are diagnostic changes, not accepted rendering changes. All three have
been removed from production. The result does not justify restoring the old
endpoint strategy: it is already known to discard visible ray intersections.

## Controlled comparison

The scene is `ssgi_cornell`, 1920x1080, Ultra SSGI with TAA enabled, static
camera and light, fixed 1/60-second updates, 120 asset-settle frames and 120
warmup frames. Each sequence contains 64 consecutive captures, renderer frames
243-306 (camera steps 122-185). The three diagnostic `frames.csv` files match
the baseline byte-for-byte. Ultra disables checkerboard sampling; its temporal
history still compensates for the changing TAA raster jitter.

The reference uses the previously verified viewport-corrected old-branch
harness. Baseline statistics reuse the restoration captures: the accepted
source-history optimization at `b43d6433` was already shown to reproduce those
captures pixel-for-pixel, as recorded in
[the source-history report](ssgi-source-optimization.md).

All values come from the existing `examples/common/analyze_ssgi_series.py`
and its `.noise.json` outputs. They are display luminance on the 0-255 scale,
not HDR energy. Temporal variation is the RMS of each pixel's temporal
standard deviation; adjacent-frame difference is the RMS of successive-frame
differences. The fixed interior regions exclude geometric and hard-shadow
silhouettes. The analyzer's mean additionally excludes a five-pixel region
border; temporal metrics retain the full region, unchanged across runs.

| Tall-box shadow variant | Mean luminance | Temporal variation | Adjacent-frame difference |
| --- | ---: | ---: | ---: |
| Old branch `1a662cf6` | 5.4599 | 0.2223 | 0.2018 |
| Current baseline `b43d6433` | 7.5707 | 0.3387 | 0.3259 |
| Fixed temporal history pixel | 6.8247 | 0.4569 | 0.4085 |
| Legacy current-hit source UV | 7.5706 | 0.3388 | 0.3259 |
| Legacy trace endpoints | 5.8544 | 0.2361 | 0.2305 |

The short-box front is a second region on which to check the same changes.
It prevents selecting a diagnostic solely because it reduces one dark-region
statistic.

| Short-box front variant | Mean luminance | Temporal variation | Adjacent-frame difference |
| --- | ---: | ---: | ---: |
| Old branch `1a662cf6` | 62.3859 | 1.0468 | 0.6356 |
| Current baseline `b43d6433` | 66.4759 | 0.4840 | 0.3809 |
| Fixed temporal history pixel | 65.7577 | 1.0106 | 0.5991 |
| Legacy current-hit source UV | 66.4691 | 0.4835 | 0.3806 |
| Legacy trace endpoints | 63.5183 | 0.6003 | 0.4840 |

## What each experiment changes

**Fixed temporal history pixel.** Replace only the temporal history sampling
coordinate with the current integer Raw pixel. Keep motion validity,
previous-depth/world-normal validation, history weights, clipping and every
other pass. This bypasses repeated jitter-driven bilinear history resampling
for the static scene. It increases both temporal statistics on both regions,
even while reducing their mean brightness. The current reprojection therefore
helps this case; removing it does not recover the old stability.

**Legacy current-hit source UV.** Sample the selected previous lighting source
directly at the current hit texel-center UV, as the old Raw shader did. Preserve
global source availability and camera-cut flags, but bypass hit motion,
previous-grid conversion and the depth-footprint rejection. Leave current
tracing, continuous hit coordinates used elsewhere, lighting terms and the
denoiser unchanged. The nearly unchanged statistics provide no evidence that
these source-history checks cause the remaining static Cornell difference.
They do not test moving objects or newly exposed surfaces, for which the
checks remain necessary.

**Legacy trace endpoints.** Transplant only the old Raw endpoint-selection
block. Reject an invalid projected start; start the end at the configured
maximum distance; if it projects outside either the unjittered or jittered
viewport, halve the distance up to four times; fall back if it is still
invalid. Use those projected endpoints without the current homogeneous
frustum clipping or endpoint roundoff clamps. Keep current representative
texel centers, random directions, Hi-Z hierarchy and refinement, continuous
hit UVs, source-history validation, lighting and the complete denoiser. The
current `max_distance <= trace_start_distance` guard remains; Cornell Ultra's
8.0 versus 0.08 does not trigger it.

This last experiment substantially changes the tall-box result toward the old
branch while making short-box stability worse than the current baseline. It
isolates the ray-segment selection as a contributor, not all differences
between the old and current implementations. It does not separate individual
newly retained ray hits, misses and their recursively fed-back lighting.

## Why the old endpoint strategy stays retired

Distance halving does not find the actual viewport intersection. It can
shorten a ray past visible geometry merely because a farther endpoint moved
outside the view. The existing analytic production-shader test
`ssgi_raw_preserves_visible_reach_and_continuous_radiance` demonstrates this:
the same visible plane must remain hit when requested reach extends from 1.84
to 1.88 or 40. The old halving strategy lost the latter intersections.
Homogeneous clipping also handles near/far-plane crossings and the actual
jittered raster boundary explicitly.

The old dark result is consequently not a ground-truth target. Tall-box
temporal variation divided by mean luminance is 4.07% on the old branch,
4.47% on the current baseline and 4.03% with legacy endpoints. Much of the
absolute variation difference accompanies a different lighting level. Neither
these ratios nor lower absolute variation prove an unbiased estimator or
better light transport: the retained SSGI model uses artistic attenuation,
environment fallback and recursive scene-color feedback.

These controlled results cover one static scene, one resolution, one GPU and
one 64-frame interval. They do not establish a complete cause for every SSGI
artifact or guarantee dynamic-scene behavior. The representative-point,
history-validation, world-normal, projection and Hi-Z correctness fixes remain
in place. Further stability work should measure lighting and temporal changes
together, include motion/disocclusion and multiple regions, and preserve
visible ray reach rather than suppressing transport to reproduce a darker
reference.

## Local evidence

All three diagnostic binaries and source patches are under
`target/ssgi-shadow-followup/<variant>/`, where `<variant>` is
`temporal-fixed-history-pixel`, `source-legacy-current-hit-uv` or
`trace-legacy-endpoints`. Each `manifest.json` records the base revision,
binary SHA256, source hashes and successful embedding checks for all eight
complete SSGI/TAA/Hi-Z/physical shader sources. Their binary hashes are:

| Variant | SHA256 |
| --- | --- |
| Fixed temporal history pixel | `a5605be087625d764bcc34f16765d09c66b0be2daef0a87793f75257763814f5` |
| Legacy current-hit source UV | `2d3d056243710c41e6834d0da7fd726f8132f892d6052228e1dd595ff2cc2f6d` |
| Legacy trace endpoints | `ff51ca96f2b68f97101bea7f0b02ebb5a11c6518e7e744f7bf91845dab282ef3` |

The exact generated shader variants, descriptions and source manifests are in
`target/ssgi-shadow-followup/shader-variants/`; `generate_diagnostics.py`
recreates them from fixed Git revisions without changing production source.
`run-diagnostics.py` builds and captures each variant while restoring the
production files afterward. Captures and analyzer results use
`<variant>-ssgi_cornell-1920x1080-static.series/` and the sibling
`.noise.json` files in `target/ssgi-shadow-followup/`.

The statistics for the accepted baseline and old reference are respectively:

- `target/ssgi-reference-restoration/restored-ssgi_cornell-1920x1080-static.noise.json`.
- `target/ssgi-noise-diagnostics/gaussian-fixed-ssgi_cornell-1920x1080-static.noise.json`.

The corresponding accepted source-optimization executable and manifest are in
`target/ssgi-source-optimization/optimized/`; its binary SHA256 is
`842582672e7648aad160a3d91f10ce4646fe25d2fd15a93942a02eb8269f1db6`.
The old viewport-corrected executable and manifest are in
`target/ssgi-noise-diagnostics/gaussian-viewport-fixed/`; its binary SHA256 is
`af4403d09a1757ff7e5a4d8d4eab9f0051b38503731ec108a6879ca61891165b`.
The baseline optimization manifest names its pre-commit build base
`254d307c`; its source hashes and saved patch identify the accepted behavior
later committed as `b43d6433`.
