# Myth Collision Stream 0.1 fixture

`surface.mcs` is a canonical Toolchain-produced Packed MCS fixture for Engine
range, Package, query, and Walk integration tests. It was authored from the
Toolchain `tests/fixtures/mgs-1.0-fc/scene.mgs` fixture with the `surface`
recipe, seed `[0, 0, 0]`, and the production large-surface pipeline.

- Source MGS file SHA-256: `fde81d2211cb61e033b9c3752529bae8ca740d1738e954895a265477c3dbafeb`
- Authenticated MGS packed-index SHA-256: `ce63e81585629824f6101e6bf912e912cc81babe36068ad0503f1ef92adc8421`
- MCS recipe SHA-256: `29fb37acfee0a3923861719994823cce90404ff86528a2e6e46acf3b4c78901d`
- MCS packed-index SHA-256: `31634a87a4b86d2cec6eea27f502994f883d3b45d5ca2e184f558899c54ab3c9`
- MCS file SHA-256: `3268961f53b0f5573cfbaaaaebbd6adaa872859b7e1cd1b588917779b8c89fae`
- File length: `2256` bytes
- Lattice: origin `[-3.4, -0.4, -0.4]`, voxel size `0.05`, voxel counts `[116, 20, 16]`
- Directory: one Shard, two mixed-tile records, two Pages
- Decoded Pages: `1244` bytes, `127` node words, `84` mixed leaves

The two independently authenticated mixed Pages are intentional: the fixture
must exercise cross-Page range planning and query parity rather than only the
bootstrap or an all-solid fast path.

Generation command (from the Toolchain repository):

```text
myth-3dgs mgs generate-collision tests/fixtures/mgs-1.0-fc/scene.mgs \
  -o surface.mcs --preset surface --seed 0,0,0 --large-surface \
  --output-format myth-collision-stream-v0.1-packed --json
```
