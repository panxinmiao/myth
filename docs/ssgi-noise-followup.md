# SSGI shadow noise follow-up

> Historical implementation: the estimator described here is superseded by
> the [SSGI reference restoration](ssgi-reference-restoration.md).

The reported regression is visible in the actual `ssgi_cornell` scene: dark
receiver surfaces and cast-shadow regions retain conspicuous grain. The
`gaussian-runtime` branch (`1a662cf6`) is the user's visual reference. The
current starting point is `85528d7e`; its SSGI code matches the previously
measured `46ea2c78` revision. SSR's accepted reflection-motion improvements are
outside this correction.

## Diagnosis

The Cornell scene, materials, light, camera and Ultra SSGI preset values did not
change between the reference branch and the current starting point. Its
interactive update animates the point light, however, whereas the original
cost benchmark froze authored object and light transforms. Both fixed and
moving light conditions therefore need image validation.

Two changes in the denoising contract explain why the old filter parameters
became inadequate:

- Temporal integration averages linear RGB, but its first and second luminance
  moments were computed after `log2(1 + luminance)`. The variance of an average
  of log samples does not describe the average of linear samples. The mismatch
  is particularly pronounced for sparse bright hits among dark samples.
- The filter moved from raw spatial variance to variance of the accumulated
  mean, and propagates reduced variance through successive spatial levels.
  Ultra's luminance threshold multiplier remained 0.30. This makes ordinary
  differences between noisy samples look like edges, suppressing the very
  averaging that should remove the noise.

The chosen correction keeps luminance moments and spatial luminance differences
in the same linear domain, then calibrates the threshold in units of the
accumulated estimate's standard deviation. It preserves ray reach, intensity,
sampling budget, temporal response and geometric rejection. Linear luminance
moments are also used by NVIDIA's
[SVGF reference temporal pass](https://github.com/NVIDIAGameWorks/Falcor/blob/master/Source/RenderPasses/SVGFPass/SVGFReproject.ps.slang);
its filter parameters cannot be copied directly because this engine estimates
the variance of the accumulated mean using an effective sample count.

## Validation approach

The example benchmark supports diagnostic luminance-threshold overrides,
consecutive final-frame readbacks, and the same moving-light trajectory as the
interactive example. Readbacks run after the timed frames. Reports retain both
region brightness and spatial/temporal variation so that a darker indirect
contribution cannot be mistaken for successful denoising.

The behavioral GPU regression exercises the production temporal and spatial
shaders using a known distribution of sparse incident lighting. Its reference
is the independently known expected radiance and ensemble variance, with a
geometric boundary to check that smoothing does not mix unrelated surfaces.
Real-scene validation additionally checks stable illumination, moving shadows
and camera motion. Performance changes are measured separately after the
quality correction is frozen.

## Quality results

The production GPU fixture integrates 100 frames of independently generated
lighting samples. For an incident-radiance mean of 2 and theoretical accumulated
variance 1.04348, the actual temporal output has mean 1.99565 and variance
1.06289. The corrected metadata estimates 1.04257. Substituting the old temporal
template, while keeping the same inputs and actual output variance, estimates
only 0.16370 and fails the statistical assertion. This negative control is saved
separately from the passing production run.

With an explicit sigma scale of 4, the four production spatial levels reduce
the fixture's variance to 0.00509. Its mean becomes 1.92550, a 3.5% decrease due
to the nonlinear filter's selection bias; the test does not claim an unbiased
spatial estimator. The adjacent opposite-facing constant-lit surface retains
its value within 0.01. No quality setting reduces GI intensity or ray budget.

The default and all presets now use a luminance sigma scale of 4. Explicit
custom `luma_phi` values are retained; applications with old custom thresholds
should recalibrate them for the linear standard-deviation interpretation. The
following
1080p fixed-light results use 64 consecutive displayed frames and fixed regions
inside the surfaces. Spatial grain is the RMS residual from an 11x11 local
average. Temporal variation is the RMS of per-pixel standard deviations. Both
are measured in displayed luminance on the 0–255 scale, not linear radiance.

| Region | Before spatial grain | Corrected spatial grain | Before temporal variation | Corrected temporal variation |
| --- | ---: | ---: | ---: | ---: |
| Tall box shadow | 4.086 | 0.373 | 4.700 | 1.074 |
| Green wall shadow | 3.263 | 0.354 | 3.649 | 0.868 |
| Floor shadow | 7.633 | 0.606 | 8.632 | 1.727 |

These correspond to roughly 89–92% less spatial grain and 76–80% less temporal
variation in the sampled regions. Mean displayed luminance increases from
10.91 to 12.55 on the tall box and from 28.99 to 33.38 on the floor: the noise
reduction is not achieved by making the indirect light darker. These regional
statistics are not a ground-truth illumination comparison or a universal bound.

The user's `gaussian-runtime` reference really is steadier in this scene:
its tall-box / green-wall / floor temporal variations are 0.222 / 0.186 / 0.219.
Its corresponding means are 5.46 / 21.97 / 22.43, versus the corrected version's
12.55 / 26.89 / 33.38. The old branch also uses a different source-feedback,
environment-fallback and distance-attenuation model. The remaining stability
gap must not be dismissed as just a brightness difference, but reverting those
lighting contracts would conflate smoothing with a different GI contribution.
The correction removes the conspicuous grain regression; some low-frequency
variation remains and parity with that old branch is not claimed.

A sigma-scale-8 probe provides only a further 18–21% reduction in static
temporal variation and does not close that gap. Scale 4 remains the default.
Moving-light and camera-yaw sequences retain visible geometric shadow edges;
their fixed-screen-region temporal statistics also contain real lighting and
silhouette motion and are therefore not reported as pure noise reduction.

The old-branch benchmark needed its legacy camera viewport size explicitly set
to match the old interactive application's initialization. Samples taken before
that adaptation produced incorrect full-screen jitter and were rejected. The
reference images above use the corrected harness and unmodified old shaders.

Reproduction commands, frame indices and region definitions are provided by
`examples/common/screen_space_bench.rs` and
`examples/common/analyze_ssgi_series.py`. Frozen executable/source manifests and
all captures are under `target/ssgi-noise-diagnostics/`; the old-template failure
and passing statistical regression are under `target/ssgi-variance-proof/`.

Verification passed all 680 renderer library tests and eight headless integration
tests, including the accepted SSR normal-map and camera-motion behavior, TAA MASK
depth and transparent coverage, and screen-space feature transitions. The
renderer compiled with `3dgs,debug_view,rdg_bench_support`. After removing an
unsuccessful performance experiment, all eleven SSGI checks and both runtime
screen-space integration tests passed again. Independent review found no
blocking issue in the statistical domain or geometric rejection.

## Performance follow-up

The retained optimization uses the hit depth already loaded and validated by
Hi-Z, instead of sampling the same depth texel again in SSGI Raw. It changes no
ray, thickness, normal, sampling or denoising rule and adds no allocation.

The quality-corrected executable with sigma scale 4 was frozen as A. B contains
only depth reuse relative to that behavior. Each resolution was measured in
both AB and BA order on the same GeForce GTX 1080 Ti / Vulkan setup as the
earlier cost report, with 120 warmup and 180 measured frames. All eight runs
received 180/180 samples, lag one and zero timestamp drops or readback errors.
Columns below report pass/encoder medians and the reduction measured from
matched renderer-frame pairs; these are serialized headless costs, not FPS.

| Resolution / order | Raw A → B (ms) | Paired Raw reduction | Full encoder A → B (ms) | Paired encoder reduction |
| --- | ---: | ---: | ---: | ---: |
| 1080p AB | 0.96768 → 0.95642 | 1.28% | 4.49638 → 4.47488 | 0.16% |
| 1080p BA | 0.97280 → 0.96051 | 1.36% | 4.51584 → 4.50458 | 0.11% |
| 4K AB | 3.84717 → 3.72531 | 3.18% | 17.46637 → 17.33427 | 0.66% |
| 4K BA | 3.87072 → 3.74784 | 3.15% | 17.51450 → 17.42643 | 0.70% |

Raw saves about 0.011–0.012 ms at 1080p and 0.122–0.123 ms at 4K. The complete
frame benefit is small, particularly at 1080p; no CPU improvement is claimed.
Every A/B final PNG and every same-version repeat matches byte for byte.
Manifests, paired distributions and captures are in
`target/ssgi-noise-diagnostics/raw-only-candidate/`.

An earlier experiment omitted the final spatial level's unused variance output
and neighbouring variance loads. Despite doing less work, that level was
6.8–7.8% slower on this adapter in both run orders. The additional pipeline
variants and attachment changes were removed; they are not part of the shipped
fix. Its rejected measurements remain under `final-candidate/` for comparison.

The larger remaining targets are Raw tracing and the first spatial level.
Potential independent experiments include reusing colour/depth/normal tiles in
the first filter level, and packing intermediate variance into otherwise unused
colour alpha while preserving zero-variance validity. These require measured
quality and performance comparisons; the failed final-level experiment shows
why fewer loads or attachments alone are not sufficient evidence of a speedup.

The subsequent [SSGI temporal stability follow-up](ssgi-temporal-stability.md)
investigates the remaining shadow flicker, including sparse-sample history
clipping, first-level spatial feedback, both-pixel filter uncertainty, and
comparison with the old branch. Its measured temporal improvement does not
yet match the old branch's absolute stability.
