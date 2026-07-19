# PlayCanvas SOG v2 conformance fixtures

These are immutable compatibility oracles generated with the MIT-licensed
PlayCanvas `splat-transform` tool. Both fixtures are pinned to:

- Tool: `splat-transform v3.1.4`
- Revision: `6f6adcbcad8f43c4137878143fd7f6788a2e3db0`

CI consumes the `.sog` files without network access or a Node.js dependency.

## Minimal SH0 fixture

`playcanvas_3_1_4_minimal.sog` is the small SH0 structural smoke fixture.

- SHA-256: `ADDF64A5ACEEB04ADFD647754CE2DCF1FFF559A4198B63C67AECFBAA8B7C4DDE`
- Size: 11,379 bytes
- Expected metadata: `playcanvas_3_1_4_expected.json`

Generation command, run from the pinned `splat-transform` checkout:

```powershell
node bin/cli.mjs --gpu cpu generators/gen-grid.mjs `
  --params width=4,height=4,spacing=1,scale=0.1,r=0.2,g=0.4,b=0.6,a=0.75 `
  minimal.sog --overwrite
```

## Non-trivial SH3 fixture

`playcanvas_3_1_4_sh3.sog` is the semantic decoder oracle.

- SHA-256: `86FAD000A9B96BD141E9EFC6AD1E74DE70A12AE66DEB2F1E524E5020378AC669`
- Size: 15,515 bytes
- 12 splats, SH degree 3, eight-entry SH palette
- Non-normalized, non-identity input quaternions covering all four omitted
  largest-component tags, including negative largest components
- Per-splat anisotropic scales, opacity and DC color
- 45 varying higher-order SH values per input splat
- Expected official-reader output: `playcanvas_3_1_4_sh3_expected.json`

The checked-in `playcanvas_3_1_4_sh3_source.mjs` is the complete input. It pins
the CPU k-means PRNG and the ZIP DOS timestamp because upstream intentionally
uses `Math.random()` for centroid seeding and the current time for ZIP entries.
This makes the resulting archive byte-for-byte reproducible, not merely
semantically equivalent.

Run the following from the pinned `splat-transform` checkout, replacing
`<myth-engine>` with the local repository path:

```powershell
$fixtureDir = Resolve-Path '<myth-engine>\crates\myth_assets\tests\fixtures\sog_v2'
node bin/cli.mjs --gpu cpu --sh-iterations 7 --max-workers 0 `
  (Join-Path $fixtureDir 'playcanvas_3_1_4_sh3_source.mjs') `
  (Join-Path $fixtureDir 'playcanvas_3_1_4_sh3.sog') --overwrite
```

`playcanvas_3_1_4_sh3_oracle.mjs` refuses to run at any other Git revision or
package version. It decodes the archive through the public official-reader path
(`readFile` plus `materializeToDataTable`) and prints the exact expected JSON:

```powershell
node (Join-Path $fixtureDir 'playcanvas_3_1_4_sh3_oracle.mjs') `
  (Join-Path $fixtureDir 'playcanvas_3_1_4_sh3.sog')
```

The expected samples are in SOG storage order after the writer's Morton
ordering. They contain decoded positions, normalized quaternions, log and
linear scales, opacity and alpha, SH0, and all 15 RGB higher-order coefficient
triples. They are an official-reader oracle rather than values copied from the
input generator.

When either oracle is intentionally refreshed, update its pinned provenance,
digest, fixture and expected JSON together.
