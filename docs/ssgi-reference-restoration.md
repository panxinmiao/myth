# SSGI reference implementation restoration

This change restores the SSGI lighting and denoising model from
`gaussian-runtime` (`1a662cf6`) on top of the accepted TAA/SSR fixes. It replaces
the estimator introduced by the intervening SSGI changes, including
`69a8e0cf`. The earlier [noise](ssgi-noise-followup.md) and
[temporal-stability](ssgi-temporal-stability.md) reports describe those earlier
implementations, not the current algorithm.

## Restored behavior

- Prefer the previous valid TAA HDR color as incident lighting. Without a
  valid TAA bank, use SSGI's own previous merged HDR color.
- Restore environment/ambient fallback, hit-normal cosine and distance
  attenuation, along with the original quality presets.
- Restore the 3x3 RGB history clamp, up-to-32-frame history length, and 5x5
  raw log-luminance variance. All A-trous levels use that same variance.
- Remove temporal luminance moments, variance propagation and first-level
  spatial history feedback. Temporal color supplies the next indirect bank.

These choices restore the established appearance. The attenuation and
recursive scene-color feedback are artistic approximations, not an unbiased
light-transport estimator. Brightness changes are expected; lower absolute
noise alone does not establish a better radiometric estimate.

## Preserved correctness and integration

The old code sampled previous lighting at the current hit UV. The restored
path reprojects the ray **hit** using its motion vector. TAA color is sampled
on its fixed output grid; the SSGI source is sampled on the previous raster
grid. A paired full-resolution R32F raster-depth history validates the source
bilinear footprint, including when TAA supplies the color. Invalid motion,
missing history and disocclusion use the environment fallback. Depth checks
use the previous inverse projection and account for binary16 motion-depth
quantization.

Current world-normal metadata, logarithmic history depth, representative
half-resolution sampling, odd-size handling, successful-submit serials and
camera-cut/resize/expiry resets remain in place. The corrected shared Hi-Z
traversal, frustum clipping and continuous hit coordinates remain in place.
No TAA, SSR or shared ray-traversal shader is rolled back.

The merged HDR output doubles as the next lighting-source history, avoiding
the old duplicate HDR render target. When neither SSR nor TAA produces a fresh
downstream color, SSGI copies its output before later in-place transparency and
overlay passes. Otherwise those passes could overwrite the lighting history
while leaving its paired opaque depth unchanged. The safe default is to copy.

## Fixed-scene comparison

All image diagnostics use the same Cornell scene, Ultra settings, 1920x1080,
fixed 1/60-second time steps, 120 asset-settle frames, 120 warmup frames and
64 consecutive captures (renderer frames 243-306). The old branch uses the
previously verified viewport-corrected harness. The regions and analyzer are
unchanged. Values below are display luminance on the 0-255 scale, not HDR
energy. Temporal variation is the RMS of per-pixel temporal standard deviation.

| Region | `gaussian-runtime` variation | Before (`69a8e0cf`) | Restored | Old / restored mean luminance |
| --- | ---: | ---: | ---: | ---: |
| Tall-box shadow | 0.2223 | 0.5603 | 0.3387 | 5.46 / 7.57 |
| Green-wall shadow | 0.1859 | 0.5577 | 0.1521 | 21.97 / 21.90 |
| Floor shadow | 0.2191 | 0.8223 | 0.1986 | 22.43 / 21.56 |
| Short-box front | 1.0468 | 0.4535 | 0.4840 | 62.39 / 66.48 |
| Lit green-wall control | 0.1523 | 0.2424 | 0.1506 | 203.85 / 203.98 |

The green-wall and floor shadows recover the reference's temporal-standard-
deviation level. The tall-box shadow remains above it, despite improving over
the preceding implementation. Its relative variation is 4.47% versus 4.07%
in the old branch, and its mean is higher. This is a remaining difference,
not proof that restoration matches the old branch in every region.

Adjacent-frame difference RMS also matters: old/restored values are
0.202/0.326 (tall box), 0.140/0.134 (green wall) and 0.146/0.181 (floor).
The restored floor therefore does not improve every flicker statistic even
though its total temporal standard deviation is slightly lower. A future
change should evaluate both metrics and visible motion, rather than tune
to one statistic.

Yaw and moving-light sequences are captured separately. Their fixed-screen
statistics include real geometry and illumination changes and cannot be
reported as pure noise. The preserved coordinate and tracing corrections
also mean the intended result is not a pixel-identical old-branch rendering.

## Verification and performance

The production raw-shader GPU fixture retains the analytic ray-reach,
depth-hole and continuous-radiance checks. It additionally verifies moving
hit-source reprojection on both source grids and rejection of invalid or
occluded history. Maximum gradient-coordinate error is 0.031 pixels.

The production denoiser fixture checks a known-mean noisy diffuse signal,
surface isolation, source extinction and immediate disocclusion rejection.
For input mean 2 and variance 1, the measured filtered mean is 1.993 and
variance 0.006; the opposite-facing surface stays isolated. Newly visible
geometry rejects the former occluder's light immediately. These are bounded
behavioral checks, not a guarantee of unbiased sparse illumination or zero
ghosting in arbitrary scenes. Tests of discarded moments and spatial-history
feedback were removed rather than kept as requirements of a different model.

Validation completed:

- `cargo test -p myth_render --lib -- --test-threads=1`: 682 passed, one
  existing ignored test.
- Eight screen-space integration tests pass, including SSR motion/normal maps,
  TAA mask/transparent coverage, CPU/GPU submission comparison, odd sizes,
  orthographic projection and runtime history transitions. The transition
  scene now includes a BLEND object and explicitly warms SSGI with SSR off
  while switching TAA off/on/off. One existing long SSR diagnostic is ignored.
- `cargo check -p myth_render --features 3dgs,debug_view,rdg_bench_support`
  passes. Formatting checks on all changed Rust files pass. Workspace-wide
  `cargo fmt --all -- --check` reports existing formatting differences in
  unrelated project, scene-I/O and editor files; those files are unchanged.

Performance uses GeForce GTX 1080 Ti / Vulkan / NVIDIA 581.57, Ultra SSGI and
TAA enabled. Each resolution runs both AB and BA order, with 120 warmup and
180 measured frames per execution. A is frozen `69a8e0cf` behavior; B is this
restoration. All eight runs have 180 samples, lag one and zero missing/dropped
samples or map errors. No compilation or other test GPU workload overlaps.
These are serialized headless RDG encoder costs, not interactive FPS.

| Resolution / order | A median (ms) | B median (ms) | Matched-frame change |
| --- | ---: | ---: | ---: |
| 1080p AB | 4.66125 | 5.03091 | +8.20% |
| 1080p BA | 4.56704 | 4.94080 | +7.69% |
| 4K AB | 18.05107 | 19.84614 | +10.10% |
| 4K BA | 17.43053 | 19.90349 | +13.46% |

This restoration is a stability/appearance correction with a measured GPU
cost, not a performance win. Raw SSGI's median grows from approximately
0.96 to 1.37 ms at 1080p and 3.74 to 5.76 ms at 4K. Restoring the first
spatial filter reduces that pass from 0.34 to 0.20 ms and 1.34 to 0.78 ms,
respectively, but does not offset the extra raw history/environment work.

Persistent SSGI texture payload also increases. For an even full-resolution
pixel count N, the previous two-bank half-resolution color/meta/moments set
uses 12N bytes. The restored half-resolution color/meta plus full-resolution
color/depth sets use 32N bytes once both banks are materialized. The logical
increase is about 39.6 MiB at 1080p and 158.2 MiB at 4K per retained view domain.
This excludes transient textures, TAA histories, allocator overhead and
driver compression; it is not a resident-VRAM measurement.

The next optimization targets are source-history sampling and redundant
history storage, keeping this lighting/denoising model fixed. Candidate
changes must preserve source disocclusion checks, TAA-off behavior and the
reference captures. The remaining tall-box difference should be investigated
separately rather than hidden by lowering GI intensity or changing all
filters again.

The [tall-box diagnosis](ssgi-shadow-followup.md) subsequently isolated the old
ray-endpoint halving strategy as a substantial contributor to that region's
darker, less variable result. Removing current history-coordinate corrections
did not recover the old result safely; the corrected ray reach is retained.

The [source-history optimization follow-up](ssgi-source-optimization.md)
implements these storage and sampling changes against this restoration's
captures. It reduces SSGI persistent payload from 32N to 20N bytes while
preserving all 192 captured frames exactly; it also records the limited GPU
timing gains and rejected sampling experiment.

Raw artifacts, executable/source manifest, captures, per-pass timings and
analysis are under `target/ssgi-reference-restoration/`. The frozen executable
is checked against all eight complete SSGI/TAA/Hi-Z/physical WGSL sources.
Its SHA256 is
`0BC5F0EAEF790ADD14D3E2054A38001554A90D4651C1D4D49F8C502D8FFDE986`.
