# MGS current-preview conformance vector

`mgs-1.0-fc-codecs-v4` is the compact development conformance vector for the
current MGS `0.9` candidate. It is generated entirely by Myth code under the
repository's MIT/Apache-2.0 license; it contains no third-party scene data.

The checked-in manifest carries the exact current `schemaVersion: "0.9"` wire
value and required per-Representation finite-support bounds. MGS has not been
frozen or released: this vector is replaced when the pre-release schema
changes, and it does not create a backward-compatibility promise for older
development artifacts.

## Coverage

One 67-splat logical asset deliberately crosses the important contracts
without multiplying fixtures:

| Contract | Covered values |
| --- | --- |
| Page codec | `myth-packed-v1`, `myth-block-position-q16-v1`, `myth-codebook-q16-v1` |
| SharedTable codec | `myth-sh-f16-v1`, `myth-codebook-q16-v1` |
| SH addressing | Indexed Packed Page and direct block-Q16 Page |
| Resource encoding | `identity` Packed/block geometry, `codebook-q16-vp8l-v1` Codebook geometry, `zstd-frame-v1` SH-F16 SharedTable, and `codebook-q16-table-rans-v1` Codebook-Q16 SharedTable |
| Transport | Loose directory, Packed `.mgs` |
| Residency | One always-resident Region; one adaptive Region with LOD0 and LOD1 |
| Spatial structure | One adaptive Region indexed by one root node |

The adaptive Region contains a 64-splat Codebook-Q16 LOD0 stored in one exact
VP8L envelope and a two-splat block-Q16 LOD1. The always-resident Region
contains one Packed splat. Consequently complete decode visits three physical
Pages and 67 physical splats, while the finest active scene selection contains
65 splats.

All Resource URIs are ASCII and are unique under ASCII case folding, matching
the current preview's cross-platform URI contract. The global total of logical
Representation splats is bounded by `u32::MAX` for native/WASM parity. That is
a schema limit contract rather than a reason to add a multi-gigabyte binary
fixture.

The Packed and block-Q16 geometry Pages and the Packed Page's four-byte SH
index Resource are identity-encoded. The Codebook-Q16 Page uses one real
`codebook-q16-vp8l-v1` Resource: 266 stored bytes restore a 1,216-byte canonical
Page. The target-independent Native/WASM schema matrix verifies its complete
envelope, RIFF framing, dimensions, Loose/Packed byte identity, and digest
without adding an image decoder to the schema crate. `myth_assets` separately
decodes this exact checked-in Resource on Native and Node/WASM, compares every
canonical Page byte, and verifies the reconstructed position bits. The two
SharedTables exercise independent production encodings: the SH-F16 table uses
Zstandard, while a 256-entry SH1 Codebook-Q16 table uses the native table-rANS
encoding (3,631 stored bytes restore 5,376 canonical bytes). Complete cooker
validation and the asset runtime Native/Node/WASM matrix decode both tables.
The block-Q16 Page retains direct addressing.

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
| `index.json` | `4136d35d60da3c76f62767054302bf16493a7fbb24e699d2b460b35e0ce62f41` |
| `scene.mgs` | `ca7f51f1e3f86360b95f718e6ba4945d0a52d247bf6c3309d66f7585908f0699` |
| Packed metadata index | `09c6aeb37f5d628a10fd84aa326f84ee27098b7662c888b31c3ee3cc06ace5a8` |
| Canonical Loose manifest | `8f544bcb2ca710dac9d102141f98399fd56ef4f82602665a6254107f460cdebe` |

The integration verifier independently pins both `index.json` and
`scene.mgs`, validates every file listed by the index, performs complete
Resource and CPU decode validation through both transports, verifies the
indexed and direct SH-addressing Resources, and compares the decoded position
summary. Its one negative check mutates a Packed payload in a temporary file
and proves that the SHA-256 integrity boundary rejects it. Envelope and runtime
tests additionally reject malformed headers, RIFFs, dimensions, decoded
lengths, effective alpha contracts, and nonzero padding alpha. Invalid binary
fixtures are synthesized in tests rather than stored in the repository.

## Reader verification

The Myth Engine repository carries the same current vector as reader input.
It is a cross-repository conformance check, not a promise to retain an older
preview reader. Verify its canonical structure, codecs, container, and
reference math without an authoring dependency:

```powershell
cargo test --locked -p myth_gaussian --test mgs_1_0_fc_target_matrix
```

The same test runs on `wasm32-unknown-unknown` through
`wasm-bindgen-test-runner`. The Engine CI also exercises Zstandard and native
Codebook-Q16 table-rANS Resource decode through the MGS asset-runtime path on
Node/WASM.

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
  target/mgs-1.0-fc-v4-reproduction
cargo test -p myth_gaussian_cook --test mgs_1_0_fc_conformance
cargo test -p myth_gaussian_cook --test mgs_support_reference_conformance
```

The generator refuses to overwrite an existing directory. Review a newly
generated copy before intentionally replacing the checked-in artifacts.
