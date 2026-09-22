# SSGI source-history cost reduction

This follow-up uses the [reference restoration](ssgi-reference-restoration.md)
at `254d307c` as its visual and performance baseline. It keeps that lighting
model, attenuation, history validation, denoiser, quality presets and ray
budget. It does not attempt to remove the remaining tall-box shadow difference
from `gaussian-runtime` by changing illumination or smoothing strength.

## Source storage

The source HDR color and raster depth are read by Raw and only later replaced
by Merge. They can therefore share one physical history bank. Indirect color
and metadata still use two banks because temporal accumulation reads previous
texels while writing new ones in the same pass.

The history registry has an explicit internal sequential-history mode. Its
logical commit tokens continue to alternate, but both tokens refer to one
physical source pair. The graph grants these imports a single full replacement
and uses its existing read-before-overwrite dependency to order Raw before
Merge. Ordinary persistent histories retain their existing restrictions and
double buffering. Late transparent/overlay composites still receive a copied
output when SSR/TAA does not supply a fresh target.

Submission and publication remain distinct. An abandoned command buffer leaves
the old source intact. Once submitted work overwrites any member, the previous
set is invalid even if publication is incomplete, unregistered or fails due
to a stale peer group. Only a complete successful commit publishes valid new
history. Invalidating actual live writes, rather than only registered commit
requests, also protects same-serial retries after publication failure.

For even viewport width and height, with full-resolution pixel count N, SSGI
persistent texture payload falls from 32N to 20N bytes, a 37.5% reduction:

| Resolution | Before | After | Saved per retained view |
| --- | ---: | ---: | ---: |
| 1920x1080 | 63.28 MiB | 39.55 MiB | 23.73 MiB |
| 3840x2160 | 253.13 MiB | 158.20 MiB | 94.92 MiB |

These are texture payload calculations, not resident-VRAM measurements; they
exclude other renderer textures, transient allocations and driver overhead.
The source pair is still maintained while TAA is enabled, preserving the
existing warm fallback when TAA is turned off.

## Sampling work

Every source-color tap maps to raster depth with the same integer offset:

```
depth_coord = color_coord + floor(0.5 + previous_raster_jitter_in_pixels)
```

The offset is zero for a raster-grid source. It is calculated once for a TAA
source, instead of converting each tap through normalized coordinates. Bounds
still reject taps outside either grid. At exact half-pixel ties this explicit
floor may differ from the old floating-point normalize/denormalize round trip;
the engine's normal 16-frame Halton sequence does not land on those ties.

One point-sampled texture gather retrieves the four R32F depths. The existing
four color loads, individual depth rejection, nonnegative color clamps and
masked bilinear normalization remain unchanged. Using the production explicit
bind layout is necessary: automatic test-pipeline reflection otherwise marks
the gathered R32F texture as filterable. No extra device feature is required.

Environment lookup and all illumination blending retain the original ordering.
A candidate that deferred environment sampling until individual miss/partial
paths was rejected: it increased measured GPU cost and introduced sparse image
differences. The accepted shader only changes depth-footprint addressing and
fetching; it retains the original color arithmetic.

## Validation

The added GPU graph test deliberately registers the replacement before the
old reader, then executes the compiled ordering across three queued frames.
Readbacks must see the previous frame before overwrite and the new color
afterward, while physical allocation count stays one. CPU lifecycle coverage
exercises abandoned, partial, unregistered and failed-publication attempts.

The production raw-shader fixture now uses the production binding layout and
covers mixed visible/occluded bilinear taps, viewport-edge normalization, both
source grids with positive and negative jitter, and nonzero environment
fallback/partial blending. Existing ray reach, depth-hole and continuous-hit
checks remain active.

Final validation:

- `cargo test -p myth_render --lib -- --test-threads=1`: 687 passed, one
  existing ignored diagnostic.
- The eight screen-space integration tests pass, covering CPU/GPU submission,
  SSR motion and normal maps, TAA material coverage, odd sizes, orthographic
  projection and runtime history transitions including TAA off/on/off with
  SSGI and a transparent object. One existing long SSR diagnostic is ignored.
- `cargo check -p myth_render --features 3dgs,debug_view,rdg_bench_support`
  passes, as do targeted Rust formatting and whitespace checks.

The frozen final candidate was compared with `254d307c` at 1080p for 64 frames
each of static camera, yaw and moving light. Frame/camera/time CSVs match and
all 192 final RGB captures are pixel-identical. A separate storage-only build
and a fresh repeat of the baseline also reproduce all 64 static captures
exactly. This validates these deterministic Cornell paths; it does not establish
equivalence for every scene, GPU or exposure setting.

## GPU measurements

GeForce GTX 1080 Ti, Vulkan, NVIDIA 581.57; Ultra SSGI with TAA enabled.
Each execution has 120 warmup and 180 measured frames, in both AB and BA order.
All eight runs report 180 samples, lag one, and no missing/dropped samples or
map errors. No compilation or other test GPU workload overlaps these runs.
These are serialized headless RDG encoder timings, not interactive FPS.

| Resolution / order | Baseline encoder median (ms) | Candidate (ms) | Median matched-frame change |
| --- | ---: | ---: | ---: |
| 1080p AB | 5.32275 | 5.30534 | -1.72% |
| 1080p BA | 5.05139 | 5.27770 | -0.45% |
| 4K AB | 21.10362 | 20.76365 | -0.34% |
| 4K BA | 20.83123 | 20.63258 | -1.49% |

The last column is the median of frame-paired ratios, not the ratio of the
two aggregate medians. The whole-encoder differences are small and affected
by timing variation: the 1080p BA aggregate median even moves in the opposite
direction. They do not establish a reliable whole-frame speedup.

Raw SSGI at 1080p is more consistent: its pass median changes from 1.37216 to
1.33837 ms in AB and 1.37933 to 1.34349 ms in BA, about 2.5% less. At 4K its
medians vary from 5.69 to 6.65 ms across these runs, so no specific 4K Raw speedup
is claimed. The principal guaranteed saving is the persistent texture payload;
shader performance still needs profiling on other hardware.

## Follow-up

Investigate the remaining tall-box shadow difference from `gaussian-runtime`
separately, with matched lighting and motion. Further GPU work should profile
the ray traversal and environment lookup without changing visibility rejection,
GI intensity, filter weights or temporal stability to obtain a timing win.

The subsequent [shadow diagnosis](ssgi-shadow-followup.md) records controlled
experiments for that difference. The [temporal-neighborhood optimization](ssgi-temporal-cost.md)
removes duplicate raw-color reads while retaining this rendering behavior.

Local raw evidence, manifests, archived rejected candidates, per-pass timings
and image comparisons are under `target/ssgi-source-optimization/`. The accepted
binary was checked against all eight complete SSGI/TAA/Hi-Z/physical WGSL
sources; its SHA256 is
`842582672e7648aad160a3d91f10ce4646fe25d2fd15a93942a02eb8269f1db6`.
