# SSGI temporal neighborhood cost

This follow-up to `b43d6433` shares the raw-color reads used by the temporal
pass's 3x3 RGB moments and 5x5 log-luminance variance. The inner 3x3 colors are
already present in the 5x5 footprint, so the shader accumulates their RGB
moments during that same traversal. Including the separately read center,
the source-level raw-color loads fall from 35 to 26 per valid GI fragment.
This is an instruction-count reduction, not a measurement of memory traffic.

Each accumulator retains its original row order, boundary clamping and safe
color treatment. The history clamp, history weights, variance floor, spatial
filter, lighting model, tracing and source-history validation are unchanged.
No new textures, persistent storage or public settings are introduced.

## Image and behavior checks

The candidate and frozen `b43d6433` behavior use the Cornell scene at 1080p,
Ultra SSGI with TAA. Static, yaw and moving-light sequences each have 64 frames
after 120 asset-settle and 120 warmup frames. The frame/camera/time CSVs match.
All 192 final RGB images are pixel-identical, including the shadow regions.
This is a bounded visual comparison, not a claim of bitwise HDR equivalence
on every GPU or scene.

Existing GPU tests cover known-mean diffuse noise, surface isolation,
light extinction, disocclusion, representative sampling and source validation.
No implementation-shaped test was added for the loop arrangement.

Final checks pass: 687 renderer library tests and eight screen-space
integration tests, including TAA coverage, SSR motion/normal maps, CPU/GPU
submission equivalence, odd sizes, orthographic projection and history
transitions. Two existing long diagnostics remain ignored (one in each
suite). `git diff --check` also passes; no Rust source changed in this batch.

## Measurements

GeForce GTX 1080 Ti, Vulkan, NVIDIA 581.57. AB and BA executions each use
120 warmup and 180 measured static frames at 1080p and 4K, with no overlapping
compilation or other test GPU workload. All eight runs have 180 samples,
one-frame lag, and zero missing/dropped samples or map errors. These are
headless serialized RDG GPU timings, not interactive FPS.

| Resolution / order | Temporal baseline median (ms) | Candidate median (ms) | Baseline / candidate p10 (ms) |
| --- | ---: | ---: | ---: |
| 1080p AB | 0.215040 | 0.190464 | 0.210944 / 0.188416 |
| 1080p BA | 0.215040 | 0.190464 | 0.210944 / 0.188416 |
| 4K AB | 1.177600 | 1.076224 | 0.815104 / 0.728064 |
| 4K BA | 1.575936 | 1.038336 | 0.824320 / 0.730112 |

At 1080p the Temporal pass consistently saves 0.024576 ms, or 11.43%. The
4K pass also measures lower, but scheduling variation makes its aggregate
median inconsistent between orders; no precise 4K percentage is claimed.
The p10 values are included to expose that distribution, not as a substitute
for the full measurements.

| Resolution / order | Encoder baseline median (ms) | Candidate median (ms) | Median matched-frame change |
| --- | ---: | ---: | ---: |
| 1080p AB | 5.176320 | 5.104640 | -0.68% |
| 1080p BA | 5.152768 | 4.835328 | -0.87% |
| 4K AB | 20.600832 | 20.630528 | -0.25% |
| 4K BA | 20.722688 | 20.734976 | -0.08% |

The last column is the median of ratios for matched frame numbers, not the
ratio of aggregate medians. Whole-encoder changes are much smaller than the
Temporal-pass saving and remain affected by timing variation. This result
does not establish a material whole-frame or cross-hardware speedup.

## Rejected candidates

Two independently measured alternatives were removed:

- Integer `textureLoad` for Raw's representative depth/normal preserved all
  64 static images, but increased 1080p Raw time by about 3-4% in both orders.
- Caching the current Hi-Z ray point/depth reduced repeated arithmetic but
  increased SSGI encoder time in both orders and resolutions (about 0.6-1.8%
  for matched frames). It also produced sparse image differences. The shared
  traversal, including SSR's path, was restored exactly.

The experiment does not determine the low-level cause of those slowdowns.
Instruction count alone cannot predict GPU cost; shader scheduling and
register usage require separate profiling. The
[shadow diagnosis](ssgi-shadow-followup.md) records three other experiments
that were intentionally limited to diagnosis and likewise not retained.

## Evidence

Raw evidence is under `target/ssgi-shadow-followup/`:

- `fused-moments/`: frozen executable, source hashes and patch. All eight
  complete SSGI/TAA/Hi-Z/physical shader sources were verified in the binary.
- `fused-moments-ssgi_cornell-1920x1080-*.series/` and
  `fused-capture-comparison.json`: matched image sequences and comparisons.
- `fused-perf-r{1,2}-{old,new}-*` and `fused-performance-comparison.json`:
  complete timing samples and distributions.
- `integer-fetch/`, `hiz-cache/`, their captures, manifests and performance
  reports: rejected candidates retained for reproducibility.

Accepted candidate binary SHA256:
`446e2b95773aece127decde3850881fd8de05db73222369d21a9ee658f4c3536`.
