# Screen-space example cost baseline

`ssr_showroom` and `ssgi_cornell` have an optional headless benchmark mode behind
`rdg_bench_support`. Their interactive and benchmark entry points call the same
scene constructor: geometry, materials, lights, environment assets, camera,
quality settings and post-processing are the actual examples. No substitute
test scene is used. Normal builds do not include the harness or enable GPU
timestamp sampling.

## Running

Run from the repository root with the example assets available:

```powershell
cargo run --release --example ssr_showroom --features rdg_bench_support -- --headless-bench --resolution 1080p --path both --tag baseline
cargo run --release --example ssgi_cornell --features rdg_bench_support -- --headless-bench --resolution 4k --path both --tag baseline
```

Run each example at both resolutions for the full eight-case matrix. Do not run
other GPU workloads during measurement. Prefer compiling all variants before
timing; background compilation and other CPU activity can affect the CPU cost
distribution. Use release builds for comparisons.

| Option | Default | Meaning |
| --- | --- | --- |
| `--resolution` | `1080p` | `1080p`, `4k`, or `WIDTHxHEIGHT` for a smoke run |
| `--path` | `both` | `static`, `yaw`, both in separate engine instances, or Cornell-only `moving-light` |
| `--frames` | `180` | Number of measured frames |
| `--warmup` | `120` | Path warmup after deterministic asset preparation |
| `--tag` | `baseline` | Output prefix; letters, digits, underscores and hyphens |
| `--output` | `target/screen-space-bench` | Artifact directory |
| `--ssgi-luma-phi` | unchanged | Cornell-only diagnostic override, applied after the Ultra preset |
| `--capture-series` | `0` | Save this many consecutive diagnostic PNGs after the timed run (maximum 512) |

The renderer must support both timestamp queries and encoder timestamps.
Unsupported hardware exits with an explicit error and produces no GPU result;
CPU wall time is never substituted for GPU time. `MYTH_ASSET_PATH`, when needed,
is a **build-time** environment variable, as in the interactive examples.

## Scene and timing contract

- The examples' interactive update callbacks are not called. Moving lights and
  props remain at their authored constructor transforms for `static` and `yaw`.
  This isolates camera motion without changing the example's scene or materials.
  Cornell's optional `moving-light` path instead uses the same light-position
  function as its interactive update, with fixed `1/60` time steps and a frozen
  camera. The animation starts at time `1/60` on the first path-warmup frame.
- The static path keeps the authored camera pose. Yaw rotates the camera around
  its fixed position by `6° * sin(2π * step / 180)`, relative to its authored
  rotation. Engine time advances by exactly `1/60` second per frame.
- The environment's image must be loaded and its GPU PMREM must be published.
  Asset-loading frames are padded to renderer frame 120, so asynchronous asset
  completion does not change the TAA Halton or SSR/SSGI frame-index phases.
  Exceeding that preparation budget fails the run. The default path warmup then
  occupies frames 121–240; samples are renderer frames 241–420. A final unsampled
  frame drains the last timing result, and its image is saved as PNG.
- Both examples retain TAA + FXAA and their default sharpening. Cornell uses
  SSGI Ultra, including four ATrous steps. Showroom starts with SSR Ultra and
  sets thickness to `0.01`; that setter changes the UI label to `Custom`, so the
  harness checks the actual Ultra-derived parameters instead of the label.
  The full settings are recorded in each JSON report.
- The live RDG execution queue is checked after warmup and on every sampled
  frame. The required SSR/SSGI, temporal, filtering, merge, TAA and FXAA passes
  must be present; the queue must remain stable. Asset bake passes must have
  finished. Timestamp pass names must match the live execution queue.

GPU durations come from the existing RDG timestamp query ring. `gpu_encoder_ms`
covers the unified encoder from the start of its prepare-time upload prefix
through the final live RDG pass. It includes the render graph's normal passes,
not just the screen-space effect. It excludes queue-owned uploads outside that
encoder, timestamp readback, image readback and presentation. Per-pass intervals
partition that encoder after the upload prefix.

The harness waits for GPU completion after each frame, outside all CPU timing
intervals. One frame stays in flight; its timestamp is collected at the next
`begin_frame`. This is a **serialized headless cost baseline**, not a measurement
of interactive frame rate or CPU/GPU overlap. `cpu_frame_ms` measures camera
update, `Engine::update` and `render_active_scene`. `cpu_submit_ms` is the RDG
Submit phase, including encoder finish and queue submission. Completion wait
time is recorded separately. CPU driver costs and scheduling noise remain
visible in the distributions.

Each case emits:

- `.csv`: matched renderer-frame CPU/GPU costs, camera step, timestamp lag,
  dropped-sample and map-error counters.
- `.passes.csv` and `.cpu-phases.csv`: every live GPU pass and CPU RDG phase.
- `.json`: adapter/driver, parameters, timing scope, sample counts and
  min/p10/median/p90/max distributions.
- `.png`: the final rendered frame for scene/readiness inspection.

The run requires all requested GPU samples and zero timestamp drops/map errors.
These checks, actual submitted frames and readable images validate the harness;
no source-text or implementation-mirroring tests are used.

## SSGI image diagnostics

The optional series is captured **after** all timed frames and their drain
frame, with timestamp sampling disabled. Its readback/PNG costs are not part of
the reported distributions. A sibling `.series/` directory contains the PNGs
and `frames.csv` mapping each image to renderer frame, path step and animation
time. The default benchmark does not perform these extra renders or readbacks.
For a quick 64-frame image diagnostic at the same sampling phases:

```powershell
cargo run --release --example ssgi_cornell --features rdg_bench_support -- --headless-bench --resolution 1080p --path static --frames 1 --warmup 120 --capture-series 64 --ssgi-luma-phi 4 --tag diagnostic
python examples/common/analyze_ssgi_series.py target/screen-space-bench/diagnostic-ssgi_cornell-1920x1080-static.series
```

The analysis script requires NumPy and Pillow. It reports fixed Cornell shadow
interior regions and a lit-wall control: mean display luminance, 11×11 spatial
high-pass RMS, per-pixel temporal standard deviation, and frame-difference RMS.
Results use displayed RGB byte values, not HDR radiance; spatial residuals also
include real shading detail and are not a ground-truth error measure. Record
mean brightness alongside noise to avoid calling a darker result a denoising
improvement. Only a frozen camera **and** light make the temporal statistic a
direct stability comparison. Fixed screen-space regions can cross silhouettes
during yaw or moving-light runs: those reports mix real scene changes with
noise and must not be described as pure temporal-noise measurements. Use those
PNG sequences to inspect motion, or reproject and mask geometry before making
stronger motion-quality claims. One timed frame in this diagnostic command is
also insufficient for a performance conclusion; use the normal cost protocol
for performance measurements.

## Reference run: `6b3fd418`

The initial baseline uses renderer/shader sources from
`6b3fd418406ef253f71f57cae21a005f1d5a017a`, extracted with `git archive` into an
isolated directory. Only the two example entry points and shared benchmark
harness were added there. This avoids changes in the working tree contaminating
the old renderer. Release executables embed the shader sources. The frozen
executables, source/binary SHA-256 hashes and build/asset manifest are saved under
`target/screen-space-bench/baseline-6b3fd418/`; per-case artifacts use the same tag.
These generated files are local benchmark artifacts, not repository assets.

Measured on NVIDIA GeForce GTX 1080 Ti, Vulkan, NVIDIA driver 581.57, with
`rustc 1.97.1`, release mode. Each row has 180 received samples, lag exactly one
frame, and zero missing samples, dropped samples or map errors. The table reports
milliseconds; CPU frame and Submit columns are medians.

| Actual example | Resolution / path | GPU encoder median | GPU p10–p90 | CPU frame | CPU Submit |
| --- | --- | ---: | ---: | ---: | ---: |
| SSR showroom | 1080p static | 11.529 | 11.093–12.303 | 0.986 | 0.643 |
| SSR showroom | 1080p yaw | 10.819 | 10.111–11.765 | 0.995 | 0.643 |
| SSR showroom | 4K static | 49.420 | 48.334–50.520 | 1.011 | 0.663 |
| SSR showroom | 4K yaw | 45.647 | 43.639–49.226 | 1.005 | 0.646 |
| SSGI Cornell | 1080p static | 4.292 | 4.263–4.738 | 0.709 | 0.474 |
| SSGI Cornell | 1080p yaw | 4.325 | 4.273–4.815 | 0.803 | 0.533 |
| SSGI Cornell | 4K static | 16.420 | 16.244–16.743 | 1.206 | 0.830 |
| SSGI Cornell | 4K yaw | 16.553 | 16.349–16.958 | 0.890 | 0.609 |

| Actual example | Resolution / path | Trace/raw median | TAA Resolve median |
| --- | --- | ---: | ---: |
| SSR showroom | 1080p static | 7.240 | 0.556 |
| SSR showroom | 1080p yaw | 6.716 | 0.571 |
| SSR showroom | 4K static | 34.695 | 2.292 |
| SSR showroom | 4K yaw | 31.212 | 2.347 |
| SSGI Cornell | 1080p static | 0.860 | 0.506 |
| SSGI Cornell | 1080p yaw | 0.858 | 0.520 |
| SSGI Cornell | 4K static | 3.237 | 2.010 |
| SSGI Cornell | 4K yaw | 3.259 | 2.094 |

SSR tracing is the largest cost in this showroom on this adapter. These are
baseline observations, not before/after speedup claims. A moving camera changes
visible work and ray traversal; static/yaw differences are not an optimization
measurement. Compare candidates with the same frame phases, scene and settings,
prefer alternating old/new executables, and inspect distributions rather than
one minimum or one median. CPU timings can require an otherwise idle-machine
repeat before making a small-cost claim.

## Isolated Feature-ID attachment comparison

The unused SSR-only `Feature_ID` attachment was measured separately from the
normal-map and ray-traversal changes. The candidate was built from the same
isolated `6b3fd418` tree with only the following production changes: request
Feature-ID for SSSS, keep normals explicitly requested by SSR, and gate the
prepass's Feature-ID output/velocity location on `OUTPUT_FEATURE_ID`. The scene,
harness and other renderer/shader code match the frozen baseline.

Each resolution/path ran old→new and then new→old, for 16 runs with 180 samples
each. Team GPU tests and compilation were paused during timing. Every run
received all samples, with lag one and zero timestamp errors/drops. The exact
source patch, manifest, binary hash, run script and paired results are stored in
`target/screen-space-bench/feature-id-only/`; individual reports use
`feature-id-r1-old`, `feature-id-r1-new`, `feature-id-r2-new` and
`feature-id-r2-old` tags.

| Showroom case | Prepass old median (ms) | Prepass new median (ms) | Paired prepass reduction, two rounds |
| --- | ---: | ---: | ---: |
| 1080p static | 0.116736 | 0.084992 | 27.83% / 27.83% |
| 1080p yaw | 0.113664 | 0.081920 | 28.07% / 27.93% |
| 4K static | 0.431104 | 0.313344 | 27.21% / 27.19% |
| 4K yaw | 0.418816 / 0.419840 | 0.303104 | 27.75% / 28.02% |

The smaller prepass cost repeats in both orders: about **0.032 ms at 1080p** and
**0.116–0.118 ms at 4K**. Matched renderer-frame full-encoder reduction medians
range from **−0.97% to +1.16%**, with inconsistent direction at 1080p; this does
not establish a stable whole-frame speedup. CPU/Submit distributions also vary
between runs and do not establish a CPU improvement. Removing the attachment
eliminates a nominal 2 bytes/pixel output (3.955 MiB at 1080p, 15.820 MiB at 4K);
these are descriptor sizes, not measured resident VRAM or guaranteed pool-peak
savings.

All four second-round old/new PNG pairs match exactly. First-round static
images differ in only 17 RGB channels at 1080p and 58 at 4K, by one byte value.
The first 1080p yaw pair has maximum channel difference 18 and mean absolute
difference 0.003226 on the 0–255 scale. That difference also occurs between the
candidate's own repeated runs; both 4K yaw old/new pairs match exactly while
repeating either executable changes some channels by up to 12. Thus fixed
camera/frame phases do not guarantee bitwise-identical final temporal images
across processes. These observations do not show a repeatable image change
caused by removing Feature-ID; the repeat-image comparison is retained alongside
the timing artifacts rather than hiding the nonzero first-round differences.

## Quality follow-up cost: `46ea2c78`

The complete correctness/quality changes through `46ea2c78` were measured with
the same eight cases, hardware, settings and frame phases. This revision includes
the ray-traversal corrections, evaluated SSR shading normals and their history
checks, and the Feature-ID cleanup. It is not a pure performance variant.
Every case received 180/180 samples, lag one, with zero missing samples,
timestamp drops or map errors. Artifacts use the `final-46ea2c78` prefix.

| Actual example | Resolution / path | `6b3fd418` GPU median (ms) | `46ea2c78` GPU median (ms) | Change |
| --- | --- | ---: | ---: | ---: |
| SSR showroom | 1080p static | 11.529 | 13.245 | +14.89% |
| SSR showroom | 1080p yaw | 10.819 | 12.527 | +15.79% |
| SSR showroom | 4K static | 49.420 | 57.052 | +15.44% |
| SSR showroom | 4K yaw | 45.647 | 52.651 | +15.34% |
| SSGI Cornell | 1080p static | 4.292 | 4.383 | +2.12% |
| SSGI Cornell | 1080p yaw | 4.325 | 4.426 | +2.32% |
| SSGI Cornell | 4K static | 16.420 | 17.011 | +3.60% |
| SSGI Cornell | 4K yaw | 16.553 | 17.200 | +3.91% |

The quality changes have a measurable GPU cost on this adapter. The table below
shows SSR pass-median changes in milliseconds, rather than attributing all of
the increase to tracing. Differences between pass medians do not sum exactly to
the difference between complete-frame medians.

| Pass | 1080p static | 1080p yaw | 4K static | 4K yaw |
| --- | ---: | ---: | ---: | ---: |
| Prepass | −0.032 | −0.031 | −0.120 | −0.115 |
| Opaque | +0.002 | +0.003 | +0.014 | +0.033 |
| SSR Trace | +1.017 | +1.066 | +4.769 | +4.473 |
| SSR Temporal | +0.134 | +0.129 | +0.540 | +0.530 |
| SSR Resolve | +0.484 | +0.435 | +1.929 | +1.817 |
| SSR Merge | +0.055 | +0.056 | +0.226 | +0.233 |
| TAA Resolve | −0.005 | −0.014 | −0.013 | −0.027 |

Trace is the largest increment, but spatial Resolve is also substantial: its
static cost changes from 0.345 to 0.829 ms at 1080p and from 1.366 to 3.295 ms at
4K. Opaque and TAA remain close to their prior costs. In Cornell, almost all of
the increment is in SSGI Raw: +0.113–0.117 ms at 1080p and +0.632–0.641 ms at 4K.
The isolated Feature-ID prepass saving remains visible, but it does not offset
the additional SSR work. This result motivates optimizing the added work while
preserving its quality contract; it must not be described as an overall speedup.
Full CPU/Submit distributions and all pass medians remain in the JSON/CSV
reports; CPU comparisons do not establish a stable improvement.

Additional 1080p static replays distinguish behavior changes from process
repeatability. Repeating the `46ea2c78` SSR executable changes only 14 pixels by
one channel value (mean absolute RGB difference 0.00000225 on the 0–255 scale),
whereas old→new differs by 0.10310 on average. Both the old and new Cornell
executables reproduce their respective images exactly; old→new differs by
2.81913 on average. The cross-version images therefore change beyond the
observed within-version noise. They are behavior/quality comparisons, not
pixel-equivalent performance optimizations. The repeated images and comparison
statistics are retained in `final-candidate/image-repeat-comparison.json`.

The measured executables were built in a fresh, independent
`target/final-candidate-build` directory and frozen under
`target/screen-space-bench/final-candidate/`. Every current SSR/SSGI shader,
physical output shader and normal-encoding helper was matched against the
embedded executable bytes, allowing only LF/CRLF normalization. The source hash
manifest corresponds to committed `46ea2c78`.

An earlier build sharing a Cargo target directory with the isolated old source
tree reused an old renderer library. The embedded-shader check caught this
before any measurement; that executable was rejected and has no timing result.
Use separate Cargo target directories for different source roots. The rejected
build diagnosis is retained in the manifest directory; the frozen original and
Feature-ID executables separately passed their expected-source checks.

## Follow-up SSR optimization against `46ea2c78`

The next variant reuses the current frame's shading-normal cache in SSR Spatial
and Merge, and computes three BRDF cosine scalars before Trace traversal instead
of retaining their input vectors through that traversal. It adds no texture or
pass. The comparison uses the frozen `46ea2c78` executable as A and the optimized
executable as B, with both AB and BA orders for every SSR case. Each execution
again has 120 warmup frames and 180 measured frames. All 16 executions received
180/180 samples, lag one, and zero missing samples, drops or map errors.
SSGI was unchanged by this optimization and was not remeasured.

The table shows complete encoder medians, followed by the median reduction
computed from matched renderer-frame pairs. This is GPU timestamp data from
the serialized headless workload described above, not an interactive FPS claim.

| SSR showroom case | Order | `46ea2c78` median (ms) | Optimized median (ms) | Paired reduction |
| --- | --- | ---: | ---: | ---: |
| 1080p static | AB | 13.306 | 12.026 | 9.59% |
| 1080p static | BA | 13.281 | 11.992 | 9.68% |
| 1080p yaw | AB | 12.496 | 11.334 | 9.30% |
| 1080p yaw | BA | 12.510 | 11.334 | 9.47% |
| 4K static | AB | 57.085 | 51.656 | 9.45% |
| 4K static | BA | 57.074 | 51.702 | 9.37% |
| 4K yaw | AB | 52.594 | 47.447 | 9.48% |
| 4K yaw | BA | 52.411 | 47.334 | 9.66% |

Both targeted passes improve in both orders. Trace's matched-frame reduction
medians range from 10.03% to 11.42%, and spatial Resolve's from 36.33% to 37.38%.
Representative AB pass medians are below. Temporal changes are small; Merge's
paired reduction is approximately 1.4–2.0%. CPU frame and Submit distributions
do not establish a CPU improvement and remain in the reports.

| SSR showroom case | Trace A → B (ms) | Spatial Resolve A → B (ms) | Merge A → B (ms) |
| --- | ---: | ---: | ---: |
| 1080p static | 8.247 → 7.397 | 0.838 → 0.527 | 0.218 → 0.215 |
| 1080p yaw | 7.764 → 6.896 | 0.768 → 0.490 | 0.213 → 0.209 |
| 4K static | 39.425 → 35.422 | 3.336 → 2.089 | 0.854 → 0.837 |
| 4K yaw | 35.555 → 31.832 | 3.092 → 1.959 | 0.835 → 0.817 |

These improvements recover most of the SSR quality changes' cost, but the
result remains more expensive than the original `6b3fd418` reference. Comparing
the optimized medians from both orders against that earlier baseline gives:

| SSR showroom case | Original `6b3fd418` (ms) | Optimized range (ms) | Remaining cost over original |
| --- | ---: | ---: | ---: |
| 1080p static | 11.529 | 11.992–12.026 | +4.01–4.31% |
| 1080p yaw | 10.819 | 11.334 | +4.76% |
| 4K static | 49.420 | 51.656–51.702 | +4.52–4.62% |
| 4K yaw | 45.647 | 47.334–47.447 | +3.70–3.94% |

This last comparison is a net quality/performance reference across revisions,
not an interleaved isolated optimization result. SSGI retains the +2.12–3.91%
cost recorded in the preceding section.

Images are not bitwise equivalent across the optimization. All four optimized
cases reproduce their respective final PNG exactly in both runs. The old
executable also reproduces the 1080p yaw and 4K static cases exactly; its 1080p
static repeat changes 14 pixels by one channel value, and its 4K yaw repeat has
mean absolute RGB difference 0.002540 and maximum 10. Cross-version differences
remain small but repeat beyond this noise in the other cases:

| Case | Cross-version mean absolute RGB difference (0–255) | Changed pixels | Pixels with a channel difference > 1 | Maximum channel difference |
| --- | ---: | ---: | ---: | ---: |
| 1080p static | 0.001017–0.001019 | 0.203–0.204% | 210 | 22 |
| 1080p yaw | 0.005572 | 1.465% | 300 | 17 |
| 4K static | 0.000876 | 0.186% | 601 | 19 |
| 4K yaw | 0.001181–0.003462 | 0.265–0.917% | 575–676 | 27 |

Most changed pixels differ by only one channel value. Inspection of complete
1080p static and yaw images showed no visible overall reflection-contour shift.
The evidence supports small reproducible numerical/image changes, not strict
pixel equivalence; these final-frame comparisons alone do not isolate their
cause or establish a new temporal-motion bound.

The optimized executable was built from the actual repository using its
exclusive `target/final-candidate-build` cache. Ten complete SSR/physical/normal
WGSL sources were matched against its embedded bytes, including the cache and
BRDF-scalar changes, and the frozen `46ea2c78` executable hash was rechecked.
The optimized binary SHA256 is
`B3026E0BD09EB9FDE7387418029AD2E7123A63F9DC5575AB86239F496F0F2FF0`.
Its source hashes and patch, timing logs, paired distributions, and image
repeatability report are retained under
`target/screen-space-bench/optimized-candidate/`; raw artifacts use
`optimized-r1-{old,new}` and `optimized-r2-{old,new}` prefixes.

## Memory limitation

This baseline has no GPU memory/VRAM telemetry. JSON reports explicitly mark
that metric unavailable. `rdg_retained_capacity_stats` accounts for CPU backing
storage and must not be reported as GPU memory. Summing logical RDG texture
descriptors would also double-count aliases and miss persistent ping-pong banks.
A future allocation ledger should count each materialized transient/persistent
physical allocation once, include retained pool entries, and clearly exclude
driver alignment, compression and unrelated GPU allocations. Such a ledger is
still an estimate, not resident VRAM measurement.
