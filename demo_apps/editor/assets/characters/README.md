# Character content pack

This directory contains the editor's character/motion **catalog metadata**.
The GLB payload is a separately licensed content pack and is not included in
the source repository. The repository's engine/code license does not relicense
these third-party character or animation assets.

## Provenance and permitted use

The project owner supplied the five original files listed below from a locally
held purchased asset pack and confirmed permission to use them. No supplier
URL, author attribution, purchase record or license text was included with the
files. The GLB metadata only identifies the Blender glTF exporter; it does not
establish a public redistribution license. These files must not be labeled CC0
or treated as part of the engine's MIT/Apache-2.0 asset distribution.

The catalog preserves the measured source filenames, clip names, byte sizes
and hashes. If distributing this content with an editor build, obtain the
required redistribution rights and supply the applicable vendor license and
attribution separately. Otherwise distribute the editor/catalog without the
payload and let users install their own licensed copy.

| Original file | Bytes | SHA-256 |
| --- | ---: | --- |
| `Mannequin_F.glb` | 1442824 | `2ee6cc3fe888d9b144afa8cc4b2ab7bfc5d13a0d5b7548df777f61f64ad65fa6` |
| `UAL1_Standard.glb` | 7618436 | `69591853d817488edaa8fd9bf8fc1d821eaeaf789f8627b3cd23b41c4ed67997` |
| `UAL1_Standard_RM.glb` | 7620504 | `be684571ed655a1b892c2c07e6e2aeca053b606c442d34004adaf1d944090d01` |
| `UAL2_Standard.glb` | 8091444 | `8cee20ab1bc55130092447e810e26df22dd2803eccc54f52137a7d54d7ab88a8` |
| `UAL2_Standard_RM.glb` | 8095936 | `814eee878f82934992d3ea746c539df25e981487109c591f5efbb8dd03286f99` |

The catalog has two character entries and 172 exact source motion entries.
The two motion packs each contain 43 actions and a paired root-motion file.
The female mannequin has a compatible known rig with different arm rest
proportions; the editor performs a validated rest-pose adjustment when binding
the selected motion. This is not a general-purpose humanoid retargeting claim.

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

GLBs in this source directory are Git-ignored. Do not force-add purchased
payload to the engine repository. The loader verifies byte lengths and SHA-256
before use, so replacing the files with another export requires a separately
audited catalog/profile update.

See the [character library user guide](../../../../docs/zh/editor/character-library.md)
for browsing, preview, scene creation, root-motion semantics and Assistant use.
