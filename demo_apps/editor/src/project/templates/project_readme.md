# Myth project

Open this directory with **File > Open project folder...** in Myth Editor. Save project
updates the manifest in this directory; scene files are saved independently.

| Path | Purpose |
| --- | --- |
| `project.myth-project.json` | Project identity, scene catalog, startup scene, shared rendering and Rust build settings |
| `scenes/` | Scene documents (`*.mythscene`) and their generated `*.mythscene.assets/` binary data |
| `assets/` | Shared source models, textures, environments and other authored resources |
| `code/` | Optional Rust project, created by **New Rust behavior** or **Run settings > Create Rust project template** |
| `.myth-editor/` | Local editor preferences, recovery snapshots and temporary preview data; created as needed |

Keep the project manifest, scenes, their binary sidecars, source assets and Rust
code in version control. The generated `.gitignore` excludes editor state and
Rust build outputs. Keep `code/Cargo.lock` for reproducible application builds.

## Rust behaviors

After initializing code, open `code/Cargo.toml` in your Rust IDE. The executable
entry point is `code/src/main.rs`; handwritten registration lives in
`code/src/behaviors.rs`. **New Rust behavior** creates a file in
`code/src/behaviors/` and maintains `code/src/generated_behaviors.rs`.

Build and run with **Build / refresh behaviors** and **Play project**. Stop the
play session, modify Rust code, then build and play again; the editor can stay
open. Opening or saving a project does not execute its code.

The preview SDK path in `code/Cargo.toml` is local to your Myth checkout. Update
it when moving machines; the SDK lives at `demo_apps/editor/crates/preview`.
The crate name remains `myth_preview`.

## Resource paths and moving the project

Scene catalog paths are relative to the project directory. Resource references
inside each scene are relative to that scene's directory, not the project root.
For example, a scene in `scenes/` can reference `../assets/models/model.glb`.
Importing an external file keeps its existing source reference; it does not
automatically copy that file into `assets/`.

Moving the complete directory preserves project-relative content. Also copy or
relink resources outside the project and update local Rust SDK paths. Keep each
scene's `.mythscene.assets/` directory with its scene. Save project does not
package dependencies, rewrite source assets or export a standalone executable.
