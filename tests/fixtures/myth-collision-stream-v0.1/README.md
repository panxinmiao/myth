# Myth Collision Stream 0.1 fixture

`surface.mcs` is a canonical Toolchain-produced Packed MCS fixture for Engine
range, Package, query, and Walk integration tests. It was authored from the
Toolchain `tests/fixtures/mgs-1.0-fc/scene.mgs` fixture with the `surface`
recipe, seed `[0, 0, 0]`, and the production large-surface pipeline.

- Source MGS file SHA-256: `de34ed1434e2d061ce5c0d278a2465567479bb87b5b8ea5d32a503c57be6b848`
- Authenticated MGS packed-index SHA-256: `210ea9b54a055bef325c0d988ecc44b4f40f067016f8467ef9bf9d5b5ac088d0`
- MCS recipe SHA-256: `29fb37acfee0a3923861719994823cce90404ff86528a2e6e46acf3b4c78901d`
- MCS packed-index SHA-256: `f5a6d1017bb62b5b7b17bb080ed49998b539d8395d3b3a5a5027979b1e6e6cc7`
- MCS file SHA-256: `64b1fd77093e183bef41a206bbec42d85b80ebb26ae71dd5fc052b1dc6bf16d2`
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
