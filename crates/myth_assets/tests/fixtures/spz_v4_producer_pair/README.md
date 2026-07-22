# SPZ v4 untagged producer-pair conformance fixture

This corpus captures the two incompatible coordinate conventions found in
untagged SPZ v4 files. All three assets contain the same 12 anisotropic SH3
Gaussians from `../sog_v2/playcanvas_3_1_4_sh3_source.mjs`.

## Pinned producers

- `@playcanvas/splat-transform` 3.1.4, revision
  `6f6adcbcad8f43c4137878143fd7f6788a2e3db0`
  - packed archive SHA-256:
    `296e3e02d3c18e4f2e13352f3c06de2ad3ff27be8815520b1b6003c77f6968fa`
  - packed archive integrity:
    `sha512-aOOvwTon3UQ1NeXhcMLWAsT1P8ygzG/FrKupzO0TVxf52rnxfXj8u3u6XG4S3vQ0cR/sqfTMyYjwYiIhz5PF2A==`
- `@adobe/spz` 0.2.2
  - npm integrity:
    `sha512-KUCw5R52rCBnfyvOOIa9nUQGfR6TEcHjYzuWDYRGb1fpkpnkci6VXFqCx/xFJ1yEN7V5gc9YxU2zIY6sEjIbhw==`
- source module SHA-256:
  `e855ce19a70fc427ed823e5f8579dc92a1c1139ee340ab6be010831cfacd9444`

The checked-in files are consumed offline; neither package is required by CI.

## Files and coordinate semantics

| File | Bytes | SHA-256 | Stored coordinate frame |
| --- | ---: | --- | --- |
| `playcanvas_3_1_4_sh3_binary.ply` | 4,305 | `6bc664252ed58f84f279343871a98d3733ee74b1cc36337c6c4c8c43e13bb5e0` | PLY/RDF |
| `playcanvas_3_1_4_sh3_splat_transform_raw_rdf.spz` | 572 | `ae9a7870953d0ff70c43ce9bff055916899f7125c790bb7aa604f2e3ad93739d` | raw RDF; load with `SplatTransformRawRdf` |
| `adobe_spz_0_2_2_sh3_rdf_to_rub.spz` | 583 | `160cc8f314ab38e0f2bb059e5bffd6a2b23ba64d465289a0242853f6380ac2e9` | official RUB; load with the default policy |

Both SPZ files deliberately have header flags `0x00` and a TOC offset of 32,
so neither contains an Adobe coordinate-system extension:

- SplatTransform converts its PLY data to an Adobe `GaussianCloud`, then calls
  `saveSpzToBuffer` with `from: UNSPECIFIED`. The RDF values are therefore
  written unchanged even though an untagged SPZ conventionally means RUB.
- The second fixture calls the same `@adobe/spz` 0.2.2 backend with `from: RDF`.
  Adobe converts positions, rotations, and SH into the official untagged RUB
  storage frame.

Myth normalizes both policies to decoded RDF and attaches
`PLY_RDF_TO_RENDER_LOCAL` (`x, -y, -z`). The integration test compares
positions, bounds, covariance, opacity, and evaluated SH3 in that common
render-local frame. Its tolerances account for SPZ fixed-point positions,
8-bit opacity/scales, 10-bit rotations, and the producer defaults of 5-bit
degree-1 and 4-bit degree-2/3 SH quantization.

## Reproduction

The commands below assume the pinned package is unpacked at
`target/splat-transform-fixture-tool/package`, as in the local M9 fixture
tooling:

```powershell
$tool = Resolve-Path 'target/splat-transform-fixture-tool/package'
$fixture = Resolve-Path 'crates/myth_assets/tests/fixtures/spz_v4_producer_pair'
$source = Resolve-Path 'crates/myth_assets/tests/fixtures/sog_v2/playcanvas_3_1_4_sh3_source.mjs'
$ply = Join-Path $fixture 'playcanvas_3_1_4_sh3_binary.ply'
$rawSpz = Join-Path $fixture 'playcanvas_3_1_4_sh3_splat_transform_raw_rdf.spz'
$officialSpz = Join-Path $fixture 'adobe_spz_0_2_2_sh3_rdf_to_rub.spz'

node (Join-Path $tool 'bin/cli.mjs') --gpu cpu --max-workers 0 `
  $source $ply --overwrite
node (Join-Path $tool 'bin/cli.mjs') --gpu cpu --max-workers 0 `
  $ply $rawSpz --overwrite
node (Join-Path $fixture 'generate_official_rub.mjs') `
  $tool $ply $officialSpz
```

`generate_official_rub.mjs` intentionally parses the generated binary PLY
itself and invokes the pinned Adobe package directly. This keeps the two SPZ
producer paths independent while guaranteeing that they consume the same PLY
bytes. Refresh the provenance, commands, digests, binaries, and conformance
tolerances together if either producer is intentionally updated.
