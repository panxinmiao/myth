# Showcase collection

The `showcase` Cargo package contains six gallery viewers and a desktop Bistro exterior viewer. Each scene keeps its own composition and controls; the six gallery scenes also retain independent web pages and entries.

| Scene | Binary / gallery ID | Local viewer |
| --- | --- | --- |
| [Character portrait](scenes/portrait/README.md) | `showcase` | `/gallery/showcase/` |
| [Myth Orrery](scenes/myth_orrery/README.md) | `myth_orrery` | `/gallery/myth_orrery/` |
| [Prism Folio](scenes/prism_folio/README.md) | `prism_folio` | `/gallery/prism_folio/` |
| [Lantern Court](scenes/lantern_court/README.md) | `lantern_court` | `/gallery/lantern_court/` |
| [Memory Grove](scenes/memory_grove/README.md) | `memory_grove` | `/gallery/memory_grove/` |
| [Lumen Tides](scenes/lumen_tides/README.md) | `lumen_tides` | `/gallery/lumen_tides/` |
| [Bistro Night](scenes/bistro/README.md) | `bistro` (desktop) | Native window |

Run commands from the repository root:

```powershell
cargo run -p showcase --bin myth_orrery --release
cargo run -p showcase --bin memory_grove --release --features 3dgs
cargo run -p showcase --bin bistro --release
cargo xtask build-app lantern_court --release
```

`cargo run -p showcase --release` opens the portrait. `build-app <id>` builds the selected scene's WASM module and enables `3dgs` automatically for Memory Grove. The full gallery build discovers all six entries from the [Cargo metadata](Cargo.toml).

Each gallery viewer keeps its entry point, web page, preview image and scene rig under `scenes/<scene>/`. Portrait and Myth Orrery expose their rigs as `showcase::portrait` and `showcase::orrery` for editor templates. The original gallery scenes provide headless capture adapters in `capture.rs`. Shared runtime code lives in `src/lib.rs`, `src/runtime.rs` and `web/showcase-runtime.js`.

The exported gallery assets in `examples/assets/<scene>/` are sufficient to run and capture the original scenes. Bistro uses an external GLB and HDR. The [Bistro preparation recipe](../../examples/assets/bistro/README.md) installs them into the default asset directory or an external root selected with `--assets`. The repository includes Bistro's metadata, lighting presets and source notices.

The `hero_capture` example and [media script](../../scripts/README-showcase-media.md) select scenes by ID.
