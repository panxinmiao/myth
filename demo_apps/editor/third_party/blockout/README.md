# Blockout proxy attribution and provenance

The static Person, Door, Desk and Chair proxies in
`../../src/previs/proxies.rs` adapt procedural model dimensions and composition
from **Blockout**, created by **Sam Wasserman (wassermanproductions.com)**.

- Author: https://wassermanproductions.com · https://wasserman.ai
- Upstream: https://github.com/wassermanproductions/blockout
- Pinned commit: `3f2d0564fd575f70fc28e9bfaa7e94b05e3955d9`
- Commit date: 2026-08-05; retrieved and adapted 2026-09-16.
- License: Apache License 2.0. The adjacent `LICENSE` and `NOTICE` are unmodified
  copies from this commit. Keep them with redistributed derivatives. The upstream
  NOTICE also requests the author's credit in documentation and about/credits UI.

The upstream README explicitly states that all of its 3D assets are generated
procedurally in code and have no external asset licenses. Its third-party notices
identify Blockout's own source as Apache-2.0. The selected implementations build
basic geometry directly; they reference no outside model, texture or motion file.
This port includes no Three.js runtime, FFmpeg binary, brand/logo asset, or
user-imported model. Blockout's separately licensed runtime components are not
redistributed by these proxies.

Evidence at the pinned commit:

- [Asset source declaration](https://github.com/wassermanproductions/blockout/blob/3f2d0564fd575f70fc28e9bfaa7e94b05e3955d9/README.md#license--credits)
- [Third-party boundaries](https://github.com/wassermanproductions/blockout/blob/3f2d0564fd575f70fc28e9bfaa7e94b05e3955d9/THIRD_PARTY_NOTICES.md)
- [Original LICENSE](https://github.com/wassermanproductions/blockout/blob/3f2d0564fd575f70fc28e9bfaa7e94b05e3955d9/LICENSE)
- [Original NOTICE](https://github.com/wassermanproductions/blockout/blob/3f2d0564fd575f70fc28e9bfaa7e94b05e3955d9/NOTICE)

## Adapted sections

All model construction comes from upstream
[`src/renderer/viewport/builders.ts`](https://github.com/wassermanproductions/blockout/blob/3f2d0564fd575f70fc28e9bfaa7e94b05e3955d9/src/renderer/viewport/builders.ts):

| Myth proxy | Blockout source |
|---|---|
| Person | `buildPerson`, lines 176–293; `person.man` height/proportions |
| Door | `furniture.door`, lines 1078–1096 |
| Desk | `furniture.desk`, lines 959–973; `tableTop`, lines 1576–1580 |
| Chair | `buildSimpleChair`, lines 1598–1618 |

Human height and category metadata are also documented in
[`src/engine/assets.ts`](https://github.com/wassermanproductions/blockout/blob/3f2d0564fd575f70fc28e9bfaa7e94b05e3955d9/src/engine/assets.ts).

## Changes made for Myth Engine

- Translated the selected static compositions to Rust `SceneDocument` recipes.
  Reused native unit-box and low-resolution sphere geometries and one shared
  neutral physical material; removed Three.js dependencies and tint callbacks.
- Preserved the door, desk and chair dimensions/local offsets in meters. Parts
  are named scene nodes beneath a separately named, ground-origin proxy root.
- Simplified the person to boxes and one sphere, preserving its 1.78 m nominal
  stature, head/leg proportions and approximate torso/limb widths. Repositioned
  the static body to make its bounds match the nominal height. Removed capsule
  geometry, skeleton/pose hierarchy, gaits, animation, and height/build controls.
- Added unique instance IDs/names, asset reuse, finite-coordinate validation,
  serialization checks and a pure candidate-document API. The editor owns
  installation, selection and the single Undo entry.

Original-file SHA-256 hashes (copied byte-for-byte):

- `NOTICE`: `9a56d5fb4beb2f358c5d976ec801cf2847c7e8753058d97f794065fdd13c5d73`
- `LICENSE`: `d02e5f841020a3ff3675f25fb30c1e2bbb67c62788ee21c00f99f778261a1960`
