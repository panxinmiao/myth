# Character content pack

This directory contains the editor's character and motion catalog. The catalog
uses separately licensed GLB files that you install from your own copy of the
content pack. The engine's MIT and Apache-2.0 licenses apply to the code.

## Provenance and permitted use

The catalog records source filenames, clip names, byte sizes and SHA-256
hashes. Distribution of the GLB files requires separate redistribution rights
and the applicable license and attribution from the asset vendor.

| Original file | Bytes | SHA-256 |
| --- | ---: | --- |
| `Mannequin_F.glb` | 1442824 | `2ee6cc3fe888d9b144afa8cc4b2ab7bfc5d13a0d5b7548df777f61f64ad65fa6` |
| `UAL1_Standard.glb` | 7618436 | `69591853d817488edaa8fd9bf8fc1d821eaeaf789f8627b3cd23b41c4ed67997` |
| `UAL1_Standard_RM.glb` | 7620504 | `be684571ed655a1b892c2c07e6e2aeca053b606c442d34004adaf1d944090d01` |
| `UAL2_Standard.glb` | 8091444 | `8cee20ab1bc55130092447e810e26df22dd2803eccc54f52137a7d54d7ab88a8` |
| `UAL2_Standard_RM.glb` | 8095936 | `814eee878f82934992d3ea746c539df25e981487109c591f5efbb8dd03286f99` |

The catalog has two character entries and 172 exact source motion entries.
The two motion packs each contain 43 actions and a paired root-motion file.
The editor adjusts the female mannequin's arm rest pose when binding compatible
motions from these packs.

## Installation

Place all five unmodified GLBs directly in `assets/characters` beside the
editor executable. A macOS app bundle also looks in
`Myth.app/Contents/Resources/assets/characters` before the executable's directory.
Alternatively, set `MYTH_EDITOR_CHARACTER_LIBRARY` to the GLBs' containing
directory before launching. If that environment variable is set, it selects
the content directory exclusively. Source builds also look in this directory
as a fallback. Finder-launched apps may not inherit terminal environment
variables, so use a default directory or launch from the configured terminal.

The Characters / Motions installation help lists the actual search directories.
Missing-content errors list the same locations. After copying the original
files from your licensed installation, click **Retry preview** in the Asset
inspector to clear the cached failure and load again without restarting.

The loader verifies the file size and SHA-256 of each GLB against the catalog.

See the [character library user guide](../../../../docs/zh/editor/character-library.md)
for browsing, preview, scene creation, root-motion semantics and Assistant use.
