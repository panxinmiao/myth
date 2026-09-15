# Blockout proxy attribution and provenance

The editor's classified greybox library in `../../src/previs/proxies.rs` and
`../../src/previs/proxies/recipes.rs` adapts procedural model dimensions and
composition from **Blockout**, created by **Sam Wasserman
(wassermanproductions.com)**. This attribution describes source provenance;
the authoring UI presents the feature as the editor's own greybox library.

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
| Person, Child | `buildPerson`, lines 176–293; `person.man` proportions and `person.child` height |
| Door, Doorway | `furniture.door`, lines 1078–1096; doorway omits panel/knob |
| Window frame | `furniture.window`, lines 1097–1106; opening replaces solid panel |
| Wall, Stairs | `prim.wall`, lines 5980–5986; `prim.stairs`, lines 5987–6001 |
| Desk | `furniture.desk`, lines 959–973; `tableTop`, lines 1576–1580 |
| Chair | `buildSimpleChair`, lines 1598–1618 |
| Office chair | `furniture.officeChair`, lines 1209–1233 |
| Dining table, Side table | `furniture.diningTable`, lines 947–952; `furniture.sideTable`, lines 974–979; `tableTop`/`tableLegs`, lines 1576–1596 |
| Couch, Bed | `furniture.couch`, lines 909–927; `furniture.bed`, lines 896–908 |
| Shelf | `furniture.shelf`, lines 1035–1049 |
| Filing cabinet, Whiteboard | `furniture.filingCabinet`, lines 1234–1248; `furniture.whiteboard`, lines 1249–1264 |
| Monitor | `furniture.monitor`, lines 1276–1288 |
| Laptop, Book | `prop.laptop`, lines 1651–1670; `prop.book`, lines 1749–1759 |
| Crate, Bench | `prop.crate`, lines 2454–2471; `prop.bench`, lines 2302–2316 |
| Floor lamp, Refrigerator | `furniture.lamp`, lines 980–992; `furniture.fridge`, lines 1107–1122 |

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
- Added the 1.20 m child as a uniformly scaled static figure. Both people support
  ordinary root/part transforms; neither provides a skeletal performance or gait.
- Expanded the native library to 24 recipes grouped as People, Architecture,
  Furniture and Props. Stable creation IDs, searchable tags and plain descriptions
  are maintained next to the actual recipe dispatch. Descriptor bounds, dimensions
  and part counts are calculated from native parts, rather than copied from the
  upstream nominal-height metadata (which can differ from actual extents).
- Replaced the office chair's five-star cylindrical base with a static cross and
  spherical casters, and floor-lamp cylinders/cones with box silhouettes. The
  floor lamp includes geometry only, not a light or behavior component.
- Opened the window frame and omitted glass; the doorway omits the door panel
  and knob. Neither frame subtracts geometry from other wall modules. Centered
  the stairs' ground footprint while retaining the five 0.40 m rises/runs.
- Reoriented cabinet, whiteboard, laptop and refrigerator fronts toward -Z.
  Made the laptop lid upright with its keyboard footprint centered on the anchor;
  raised the crate 0.01 m so no slat extends below ground; shortened shelf spacing
  and adjusted cabinet handles to remain inside the nominal height. Joined both
  table leg lengths to their actual tabletop thicknesses. All parts remain static.
- Added unique instance IDs/names, asset reuse, finite-coordinate validation,
  serialization checks and a pure candidate-document API. The editor owns
  installation, selection and the single Undo entry.

Original-file SHA-256 hashes (copied byte-for-byte):

- `NOTICE`: `9a56d5fb4beb2f358c5d976ec801cf2847c7e8753058d97f794065fdd13c5d73`
- `LICENSE`: `d02e5f841020a3ff3675f25fb30c1e2bbb67c62788ee21c00f99f778261a1960`
