# Myth Collision Stream 0.1 fixture

`surface.mcs` is a canonical Toolchain-produced Packed MCS fixture for Engine
range, Package, query, and Walk integration tests. It was authored from the
Toolchain `tests/fixtures/mgs-1.0-fc/scene.mgs` fixture with the `surface`
recipe, seed `[0, 0, 0]`, and the production large-surface pipeline.

- Source MGS file SHA-256: `94a7fca5863648fb9291c9a2e89c18f7a6bfd8f42f636b19a6f3c7fb08303f4f`
- Authenticated MGS packed-index SHA-256: `cf9d7954a83c0bae19e5af886e542964a3c1a4cd999c5a60efe173ae932970ce`
- MCS recipe SHA-256: `29fb37acfee0a3923861719994823cce90404ff86528a2e6e46acf3b4c78901d`
- MCS packed-index SHA-256: `126f3c9f688e7dc11e732400c720f87f8fd6c1623665989f3e7adf4363ad600a`
- MCS file SHA-256: `2b72c1e941e5d18934bfebabf423ab9e86faf66e1ad4e1ead22a00d5bc95da84`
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
