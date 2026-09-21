# SSGI shadow noise follow-up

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
