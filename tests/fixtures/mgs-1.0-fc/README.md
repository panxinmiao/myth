# MGS current-preview conformance vector

`mgs-1.0-fc-codecs-v2` is the compact development conformance vector for the
current MGS `0.7` candidate. It is generated entirely by Myth code under the
repository's MIT/Apache-2.0 license; it contains no third-party scene data.

The checked-in manifest carries the exact current `schemaVersion: "0.7"` wire
value and required per-Representation finite-support bounds. MGS has not been
frozen or released: this vector is replaced when the pre-release schema
changes, and it does not create a backward-compatibility promise for older
development artifacts.

## Coverage

One four-splat logical asset deliberately crosses the important contracts
without multiplying fixtures:

| Contract | Covered values |
| --- | --- |
| Page codec | `myth-packed-v1`, `myth-block-position-q16-v1`, `myth-codebook-q16-v1` |
| SharedTable codec | `myth-sh-f16-v1`, `myth-codebook-q16-v1` |
| SH addressing | Indexed Packed Page and direct block-Q16 Page |
| Resource encoding | `identity` geometry, plus `zstd-frame-v1` SharedTables |
| Transport | Loose directory, Packed `.mgs` |
| Residency | One always-resident Region; one adaptive Region with LOD0 and LOD1 |
| Spatial structure | One adaptive Region indexed by one root node |

The adaptive Region contains a two-splat block-Q16 LOD0 and a one-splat
codebook-Q16 LOD1. The always-resident Region contains one Packed splat.
Consequently complete decode visits three physical Pages and four physical
splats, while the finest active scene selection contains three splats.

All Resource URIs are ASCII and are unique under ASCII case folding, matching
the current preview's cross-platform URI contract. The global total of logical
Representation splats is bounded by `u32::MAX` for native/WASM parity. That is
a schema limit contract rather than a reason to add a multi-gigabyte binary
fixture.

All three geometry Pages and the Packed Page's four-byte SH index Resource are
identity-encoded so the lightweight Native/WASM matrix can execute every Page
decoder and both SH-addressing modes without bringing a Zstandard decoder into
the schema crate. The block-Q16 Page retains direct addressing. The two
compressed SharedTables are decoded both by the complete cooker validation and
by the asset runtime in the Node/WASM matrix.

The adjacent
[`mgs-support-reference-v1.json`](../mgs-support-reference-v1.json) vector
covers the three Page reconstruction paths, constant and non-constant position
extents, final position-zero canonicalization, zero scale, quaternion tolerance
boundaries, canonical `f32` JSON, finite support, PSD repair, and outward-`f32`
rounding. Its exact SHA-256 is
`ac8791c5a8e4972d4aa6ae105aa4efe217ff6bb3c99f20bc0b65203df6197049`.
Camera/selection policy is non-wire behavior and is validated independently by
runtime tests and the release-corpus gate.

## Fixed identities and expected decode

`index.json` is the machine-readable authority for:

- every Loose file and Packed container byte length and SHA-256;
- the Packed metadata-index SHA-256;
- the manifest graph counts and coverage matrix; and
- every decoded Page position as exact `f32` bit patterns.

Top-level identities:

| Object | SHA-256 |
| --- | --- |
| `index.json` | `e37441eec96bcd5437390e297e76220259e22ae21a2250927d3109c479f9c649` |
| `scene.mgs` | `b0beb0537c04cfdf0c9fcf7dc87b26f784a4375a4ed700eedd2ead074e521c68` |
| Packed metadata index | `200966307d2be9ff662ca5164b89a2b5583fbc5eaf73b5d76487dc894048d00a` |
| Canonical Loose manifest | `481e915a36236ce5d75c7bcc50caea57bf781df9808a2755718fc5c88f47d15b` |

The integration verifier independently pins both `index.json` and
`scene.mgs`, validates every file listed by the index, performs complete
Resource and CPU decode validation through both transports, verifies the
indexed and direct SH-addressing Resources, and compares the decoded position
summary. Its one negative check mutates a Packed payload in a temporary file
and proves that the SHA-256 integrity boundary rejects it. Invalid binary
fixtures are not stored in the repository.

## Reader verification

The Myth Engine repository carries the same current vector as reader input.
It is a cross-repository conformance check, not a promise to retain an older
preview reader. Verify its canonical structure, codecs, container, and
reference math without an authoring dependency:

```powershell
cargo test --locked -p myth_gaussian --test mgs_1_0_fc_target_matrix
```

The same test runs on `wasm32-unknown-unknown` through
`wasm-bindgen-test-runner`. The Engine CI also exercises Zstandard Resource
decode through the MGS asset-runtime path on Node/WASM.

## Authoring reproduction

The generator and full writer-side verifier live in the separate public
`myth-gaussian-toolchain` repository. From a Toolchain checkout, verify that
the checked-in artifacts exactly match the generator:

```powershell
cargo run -p myth_gaussian_cook --example generate_mgs_conformance -- `
  --check tests/fixtures/mgs-1.0-fc
```

Generate an independent copy into a path that does not yet exist and run the
focused writer-side conformance gates:

```powershell
cargo run -p myth_gaussian_cook --example generate_mgs_conformance -- `
  target/mgs-1.0-fc-v2-reproduction
cargo test -p myth_gaussian_cook --test mgs_1_0_fc_conformance
cargo test -p myth_gaussian_cook --test mgs_support_reference_conformance
```

The generator refuses to overwrite an existing directory. Review a newly
generated copy before intentionally replacing the checked-in artifacts.
