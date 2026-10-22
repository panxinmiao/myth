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

`cargo run -p showcase --release` still opens the portrait. `build-app <id>` keeps the existing scene IDs and URLs, builds the selected binary into its own WASM module, and enables `3dgs` automatically for Memory Grove. Other scene builds do not require Gaussian support. The full gallery build discovers all six entries from this package's [Cargo metadata](Cargo.toml).

Scene files live under `scenes/<scene>/`: `main.rs`, `web/` and `preview.jpg`. Each scene keeps its composition in `rig.rs`; Portrait and Myth Orrery also expose that rig through `showcase::portrait` and `showcase::orrery` for editor templates. The five original scenes keep their headless adapter in `capture.rs`. Common Rust lifecycle code lives in `src/lib.rs` and `src/runtime.rs`; browser lifecycle code lives in `web/showcase-runtime.js`. Sharing these helpers does not combine the scenes into one runtime or one WASM download.

Runtime assets remain in `examples/assets/<scene>/`, preserving the gallery's shared asset URLs. Editable `.blend` files, authoring scripts and intermediate images stay local in Git-ignored `.local-showcase/<scene>/`. Exported assets and provenance remain sufficient to run and capture the original gallery scenes from a fresh checkout. Bistro is an exception: its large GLB and HDR are external runtime assets. Install them with the [Bistro preparation recipe](../../examples/assets/bistro/README.md), either into the ignored local asset paths or under an external root selected with `--assets`. Its small metadata, lighting presets and source notices remain in the repository.

The existing `hero_capture` example and [media script](../../scripts/README-showcase-media.md) continue to select scenes by ID. Moving adapters and rigs changes capture provenance: render fresh frames before using `-SkipRender` with an old capture directory. The portrait remains independently available, and Myth Orrery continues to supply the documentation homepage hero.
