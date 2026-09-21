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
| `--path` | `both` | `static`, `yaw`, or both in separate engine instances |
| `--frames` | `180` | Number of measured frames |
| `--warmup` | `120` | Path warmup after deterministic asset preparation |
| `--tag` | `baseline` | Output prefix; letters, digits, underscores and hyphens |
| `--output` | `target/screen-space-bench` | Artifact directory |

The renderer must support both timestamp queries and encoder timestamps.
Unsupported hardware exits with an explicit error and produces no GPU result;
CPU wall time is never substituted for GPU time. `MYTH_ASSET_PATH`, when needed,
is a **build-time** environment variable, as in the interactive examples.

## Scene and timing contract

- The examples' interactive update callbacks are not called. Moving lights and
  props remain at their authored constructor transforms. This isolates camera
  motion without changing the example's scene or materials.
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

## Memory limitation

This baseline has no GPU memory/VRAM telemetry. JSON reports explicitly mark
that metric unavailable. `rdg_retained_capacity_stats` accounts for CPU backing
storage and must not be reported as GPU memory. Summing logical RDG texture
descriptors would also double-count aliases and miss persistent ping-pong banks.
A future allocation ledger should count each materialized transient/persistent
physical allocation once, include retained pool entries, and clearly exclude
driver alignment, compression and unrelated GPU allocations. Such a ledger is
still an estimate, not resident VRAM measurement.
