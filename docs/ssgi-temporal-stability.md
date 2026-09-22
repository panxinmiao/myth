# SSGI temporal stability follow-up

> Historical implementation: the estimator described here is superseded by
> the [SSGI reference restoration](ssgi-reference-restoration.md).

The previous [SSGI noise correction](ssgi-noise-followup.md) removed much of
the visible grain, but the user's remaining shadow flicker is reproducible.
This follow-up starts at `b9332c74` and isolates loss of valid temporal light in
sparse ray samples. The `gaussian-runtime` reference remains `1a662cf6`.

## Sparse samples were clearing valid history

The temporal pass clipped history against the current frame's 3x3 raw RGB
mean and standard deviation. A screen-space ray miss contributes zero, so a
neighbourhood with no bright hits collapses the clipping envelope almost to
zero. The surface and its illumination may still be unchanged. A later bright
hit restores some light, which creates a pulse that spatial filtering spreads
over the surface.

This is a measurable estimator failure. The added production-shader fixture
uses independent samples with probability 0.05 of radiance 8, giving an
independently known expected radiance of 0.4. Its nine-sample neighbourhood is
all dark with probability `0.95^9`, approximately 63%. Under the previous
clipping rule, the measured temporal mean is only 0.11260; the spatially
filtered mean is 0.05320. The negative control fails the expected-radiance
assertion. With guarded clipping, the temporal mean becomes 0.40749.

The earlier fixture guaranteed one bright sample in every 2x2 block. That
fixture remains useful for the linear-moment contract, but could not expose
an all-miss neighbourhood. The independent sparse fixture covers this actual
behavioural gap rather than asserting a particular shader implementation.

## Guarding clipping and reusing spatial history

Clipping still uses the current neighbourhood, with a lower bound on its
extent derived from accepted raw temporal uncertainty. If `m1` and `m2` are
the stored first and second raw luminance moments, and `H` is the luminance of
the accepted history colour, the guard uses:

```text
history_sigma = sqrt(max(m2 - m1*m1, 0) + (H - m1)^2)
clip_sigma_rgb = max(current_rgb_sigma, history_chromaticity * history_sigma)
```

The guard uses raw-sample variance, not variance divided by effective sample
count. A small number of current misses cannot establish that a sparse light
has disappeared. The mean-difference term also covers history colour gathered
from neighbouring rays by the spatial feedback described below. A spatially
uniform constant signal still has no such uncertainty once its history has
converged. Geometry validation, invalid motion rejection and camera-cut resets
continue to decide whether history may be used at all.

The first A-trous level now supplies the next frame's colour history. Temporal
colour writes to a transient texture; step 1 writes directly into the existing
persistent indirect bank. Further levels remain transient. Atomic history
publication still requires the colour, geometry metadata and raw moments to
have live writers and a successfully submitted frame. This preserves the pass
count and the number of persistent history textures.

The small feedback kernel uses depth and normal weights without selecting
samples by their noisy luminance. Repeated luminance selection in that kernel
preferentially rejects rare bright samples and compounds a dark bias across
frames. The geometry-only first level avoids that particular repeated
selection; subsequent spatial levels retain luminance weighting. This does
not establish an unbiased overall estimator: temporal clipping, screen-space
visibility and the later nonlinear filters still affect the result.

Later levels compare luminance differences against uncertainty from both
pixels, using `luma_phi * sqrt(center_variance + sample_variance)` instead of
the centre's variance alone. A dark centre with few recent bright hits should
not unilaterally reject a bright neighbour whose estimate is still noisy.
The neighbour's variance was already loaded for variance propagation; the
same value now also controls this weight, with no additional texture sample.
Luminance edge weighting remains active after the feedback level. Because
spatially filtered neighbours are correlated, this combined uncertainty is
still a filtering heuristic rather than an exact variance-of-difference model.

Metadata and moments continue to describe the raw temporal samples, not the
exact distribution of the spatially filtered history. Their variance is a
filtering uncertainty heuristic, with no general upper-bound guarantee.
Colour alpha retains the centre's temporal effective count; spatial neighbours
are not counted as additional independent temporal samples. Repeated spatial
feedback can still diffuse small lighting details, so response to moving
lighting and disocclusion needs separate validation.

## Fixed-scene measurements

These are 64 consecutive 1920x1080 `ssgi_cornell` frames, renderer frames
243-306, with a frozen camera and light. The regions and analyzer are the same
as the preceding report. Values use displayed luminance on the 0-255 scale,
not linear HDR energy. Temporal variation is the RMS of per-pixel temporal
standard deviations.

| Shadow region | Starting temporal variation | Final temporal variation | Reduction | `gaussian-runtime` reference |
| --- | ---: | ---: | ---: | ---: |
| Tall box | 1.0735 | 0.5603 | 47.8% | 0.2223 |
| Green wall | 0.8676 | 0.5577 | 35.7% | 0.1859 |
| Floor | 1.7266 | 0.8223 | 52.4% | 0.2191 |

The final implementation combines guarded clipping, geometry-only first-level
feedback and both-pixel uncertainty in later filters. Its absolute temporal
variation remains substantially above the old branch. The stability gap is
not closed, despite the improvement over the starting revision.

| Shadow region | Starting mean luminance | Final mean luminance | `gaussian-runtime` reference |
| --- | ---: | ---: | ---: |
| Tall box | 12.55 | 21.67 | 5.46 |
| Green wall | 26.89 | 33.00 | 21.97 |
| Floor | 33.38 | 50.41 | 22.43 |

The correction retains more indirect illumination; reducing GI brightness
does not account for the improvement. The old branch has different source
feedback, environment fallback and distance attenuation, so neither its
brightness nor its stability is a radiometric ground truth. Those differences
also do not excuse the remaining absolute stability deficit.

For the box/wall/floor regions, guarded clipping alone gives temporal standard
deviations of 0.613/0.635/0.945; adding geometry-only feedback gives
0.602/0.629/0.911. Those intermediate results isolate the clipping guard as
the larger improvement. Final adjacent-frame difference RMS is
0.410/0.403/0.562 versus the starting 0.797/0.661/1.410. It is slightly higher
than guarded clipping alone at 0.392/0.377/0.534, so the complete filter is not
better on every temporal metric. Visible flicker should not be assessed from
a single statistic or from single-frame grain alone.

Removing luminance weights from every spatial level smoothed more but removed
radiometric edge guidance, so only the small feedback kernel uses geometry-only
weights. An SSGI-local R2 probe gave a small, inconsistent benefit and was not
retained. The accepted SSR sampling path and shared blue-noise utility are
outside this correction.

## Behavioural checks and limits

The renderer library suite passes 683 tests, with one existing ignored test.
All eight screen-space integration tests pass, including SSR motion and normal
maps, TAA coverage and runtime attachment transitions. The renderer compiles
with `3dgs,debug_view,rdg_bench_support`. After preserving the existing minimum
luminance-threshold floor in the final shader, all fourteen SSGI tests pass.
Three new behavioural checks exercise independent sparse illumination,
repeated first-level spatial feedback and rejection of an occluding surface's
history. Their mean-radiance checks use the independently known expectation
0.4, rather than a saved rendering or shader-derived expected value.

With feedback enabled, the final shader measures a history-colour mean of
0.40876 and a final filtered mean of 0.40863 against the expected 0.4. Its final
variance is 0.000801. After extinguishing the source for 32 frames, the final
mean is 0.001515, below 1% of its former expected value. A separate disocclusion
case returns exactly zero on the first newly visible frame. The fixture also
keeps an opposite-facing constant-lit surface isolated. These are bounded checks on that synthetic
distribution and geometry; they do not establish zero ghosting, an immediate
response for arbitrary moving shadows, or a universal 32-frame response bound.
These response checks use Ultra's existing temporal alpha of 0.16; neither
the alpha nor the sampling budget was changed to obtain stability.

The final release executable also captures 64-frame moving-light and yaw
replays. Inspected frames preserve geometric silhouettes and moving shadow
edges; this is a visual check, not a quantitative motion-error bound.
Their fixed-screen-region temporal statistics include real shadow
motion, lighting changes and newly visible surfaces, and must not be reported
as pure Monte Carlo noise measurements.

Raw captures and measured statistics are retained under
`target/ssgi-stability-diagnostics/`. The final release captures use the
`release-final` prefix and reproduce the static metrics from `pair-variance`;
intermediate probes use `baseline`, `guarded-clip` and
`geometry-feedback`. The negative control is `old-clamp-test.log`, and the
guard-only synthetic measurements are in `guarded-tests.log`.
The final synthetic measurements are in `final-ssgi-tests.log`.
The old-branch reference captures remain under
`target/ssgi-noise-diagnostics/gaussian-fixed-*`. These image diagnostics use
one timed frame followed by readbacks, so they provide no performance result.

## Release cost comparison

Performance is measured separately using the frozen `b9332c74` behaviour as A
and the final correction as B, on GeForce GTX 1080 Ti / Vulkan, NVIDIA 581.57.
Each resolution runs in AB and BA order, with 120 warmup and 180 measured
frames per execution. All eight runs receive 180 samples, lag one, with no
missing samples, drops or map errors. No compilation or other GPU workload
runs during these measurements. These are serialized headless encoder costs,
not interactive FPS or CPU performance claims.

| Resolution / order | A encoder median (ms) | B encoder median (ms) | Matched-frame cost increase |
| --- | ---: | ---: | ---: |
| 1080p AB | 4.49229 | 4.52096 | 0.65% |
| 1080p BA | 4.50355 | 4.54042 | 0.84% |
| 4K AB | 17.33632 | 17.46022 | 0.79% |
| 4K BA | 17.44589 | 17.67322 | 1.02% |

The correction therefore has a small measured GPU cost. It adds no render
pass or persistent history texture; a transient Temporal colour replaces the
former first spatial output. This is not a measurement of resident VRAM.
Per-pass distributions and paired results are in `performance-comparison.json`
and the `perf-r*` artifacts. The final executable/source manifest and patch are
under `release-final/`; all eight complete SSGI/TAA/Hi-Z/physical WGSL sources
were checked against the embedded executable bytes. Its SHA256 is
`E45D55BE70E850568A04C687B3EB8C3B276F5C82EFC35B57E6DA363337E66A6A`.
