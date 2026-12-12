# Repository scripts

Run these commands from the repository root.

| Workflow | Entry point |
| --- | --- |
| Build the WebGPU Gallery | `npm run gallery:build` builds and verifies the release in `dist/gallery/`. To check an existing build, run `npm run gallery:check`. [Toolchain and options](../xtask/README.md) |
| Capture the transparent Myth Orrery loop | `pwsh scripts/build-hero-video.ps1 -Scene myth_orrery -Preset cinematic` renders the loop and poster. [Capture and encoding options](README-showcase-media.md) |
| Validate terrain on Windows | `pwsh scripts/validate-terrain.ps1` runs the core suite. Pass `-Suite Content` for streaming and editor authoring. Either suite accepts `-Gpu` for headless rendering or `-Native` for headless and windowed rendering. |
| Check terrain at scale | `pwsh scripts/validate-terrain-scale.ps1` runs the scale checks. Use `-GenerateFixtures` to cook the required fixtures on the first run. |
| Compare renderer performance | [Render-world benchmark](compare-render-world.ps1) and [Gaussian runtime benchmark](compare-gaussian-runtime.ps1) |

## GitHub Pages

**Deploy Pages** rebuilds the Gallery by default. For site-only changes, set `gallery_run_id` to a successful **Deploy Pages** run on this repository's `main` branch with an unexpired `myth-gallery` artifact (retained for seven days). Leave `gallery_redirect` off when reusing a build.

Before upload, `node scripts/stage-pages-media.mjs --out dist` checks the 13 native clips against [the pinned SHA-256 hashes](pages-media-0.4.0.json) and reports the total site size. To verify offline after assembling the compatibility pages, append `--source <local-media-0.4.0-directory>`. Keep release videos out of Git.

## Performance validation policy

The benchmark scripts provide measurements and no-regression gates. They do
not decide whether a change is worth carrying. Every performance-sensitive
change must declare its class, consumer, primary workload, expected benefit,
controls, and comparison revisions before implementation or timing begins.

### Change classes

| Class | Acceptance contract |
| --- | --- |
| Correctness repair | The reproduced defect, regression coverage, and corrected invariant pass. Performance is measured against the immediate pre-fix revision and fixed milestone baseline (`A0`). Any unavoidable tax requires an explicit acceptance record; it does not block the correctness repair or count as an optimization. The complete milestone remains subject to the cumulative `A0` gate. |
| Correctness-tax recovery | The original correctness invariant remains intact. The recovery is measurably better than the corrected revision, and the complete repair plus recovery is non-inferior to `A0`. It does not have to beat `A0`. |
| Pure performance optimization | The predeclared target workload shows a statistically supported, practically meaningful gain. Control workloads and `A0` do not regress. A hard gate `PASS` alone proves only non-regression, not that the optimization succeeded. |
| Architecture or maintainability improvement | The review identifies a concrete structural benefit, such as fewer sources of truth, ownership paths, states, unsafe contracts, duplicated implementations, or exposed capabilities. Correctness passes, the candidate is non-inferior to its immediate parent, and the cumulative milestone candidate is non-inferior to `A0`. A speedup is not required. |
| Infrastructure without a current consumer | Defer by default. Accept only with a named near-term consumer and an isolated or zero-cost disabled production path, together with explicit activation and removal criteria. |

`A0` means the immutable revision fixed at the start of a milestone. It is not
a benchmark arm. The relevant arms (`FullOff`, `NoDraw`, `Untextured`, and
`FullAuto`) must be declared for the milestone; `A0` remains fixed until the
milestone closes so that individually small regressions cannot accumulate.

### Evidence funnel

Use the cheapest evidence that can reject a candidate, and promote only a
candidate whose preceding level has a clear result.

1. **Cheap elimination.** Review semantics and call coverage, inspect release
   code shape when relevant, and use a direct harness that amplifies the target
   operation. A 2--4 paired-block whole-program run may reject a candidate but
   can never approve it. A candidate with no consumer, no causal benefit
   mechanism, or an obvious new hot branch/hash/allocation/code-size cost stops
   here.
2. **Screening.** A directional candidate may run one predeclared primary arm
   for eight complete ABBA/BAAB paired blocks, 10,000 warm-up frames, and
   100,000 measured frames per process. The runner intentionally reports
   `INSUFFICIENT_SAMPLES`; screening only rejects or promotes.
3. **Formal acceptance.** Run only the final combination or a milestone
   candidate: 8--12 complete paired blocks, at least 10,000 warm-up and 200,000
   measured frames per process, and all predeclared primary/control arms. The
   fixed-`A0` multi-arm cumulative gate runs once at milestone closure or just
   before merge, not for every micro-candidate.

If the expected whole-program gain is below `0.5%`, the direct harness must
first show a stable, explainable benefit under amplified call volume. Without
that evidence the candidate does not enter whole-program screening.

#### Early futility

Early futility is a screening-only rejection rule evaluated after complete
paired blocks. It never produces acceptance and is never used to truncate a
correctness repair or a final milestone gate.

Unless an experiment predeclares a stricter workload-specific rule, stop and
reject a micro-candidate when either condition holds:

- after three complete blocks, every paired mean delta is slower than baseline
  and their median regression is at least `+0.5%`; or
- after four complete blocks, an optimization whose declared endpoint target
  is at least `0.5%` has no block with `delta <= -0.5%` (at least a `0.5%`
  improvement) and its median delta is non-negative.

Retain every completed sample, the exact rule, evaluation point, and stop
reason. Do not invent or change a futility rule after seeing results. A
candidate that is not rejected merely advances to the next evidence level.
These are currently predeclared manual review rules: the runner persists each
completed process in `raw.csv` but does not yet stop a screen automatically.

### Formal no-regression gate

[`compare-render-world.ps1`](compare-render-world.ps1) is the authority for
formal eligibility and statistics. Policy v2 requires the paired mean and
median bootstrap 95% CI upper bounds to be at most `+2%`, paired block-p95 to be
below `+5%`, at least eight paired blocks, 10,000 warm-up frames, and 200,000
measured frames per process. Values above median `+1%` and p95 `+3%` produce
advisory warnings.

For example, a single-arm screen can use:

```powershell
pwsh scripts/compare-render-world.ps1 `
    -BaselineRef <baseline> -CandidateRef <candidate> `
    -WarmupFrames 10000 -MeasureFrames 100000 -Blocks 8 -Arms FullOff
```

The final milestone comparison uses the fixed `A0`, 200,000 measured frames,
and its predeclared arm set. Preserve the generated `raw.csv`, run
configuration, revision identities, paired ratios, and summary together.
