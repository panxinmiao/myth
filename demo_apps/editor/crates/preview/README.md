# Myth Editor preview SDK

`myth_preview` belongs to the editor toolchain. It provides the native preview
host and the protocol shared by the editor and project-owned Rust executables.
It is kept as a small crate so a user project can build its host without
depending on the editor application or its UI.

This crate is **not an engine-core dependency**. Its location inside the editor
does not make its public contract disposable: generated user projects depend on
`myth_preview::run`, `run_with_extension`, registry reexports, request/event
types, and the versioned process protocol. Changes to these contracts require
compatibility or an explicit migration. The crate is currently distributed with
the source SDK and has `publish = false`.

## Dependency direction

- The editor and project preview executables depend on `myth_preview`.
- `myth_preview` depends on the engine and the independent `myth_project` format
  library; it does not depend on `myth_editor`, Showcase, or the private GPU
  example crate.
- Project code explicitly supplies behavior registries and any render extension.
  GPU resources stay in the host process; scene files contain author data.

## Source SDK layout

The **Myth SDK root** setting still names the engine repository root. The SDK
crate manifest is now `demo_apps/editor/crates/preview/Cargo.toml` below that
root. Newly initialized projects receive the current path automatically:

```toml
[dependencies]
myth_preview = { path = "/path/to/myth-engine/demo_apps/editor/crates/preview" }
```

The project Cargo workspace remains independent from the SDK workspace.
Creating or opening a project does not compile or execute its Rust code.

## Migrating an existing project

Earlier editor versions generated a dependency on
`<sdk-root>/crates/myth_preview`. If that SDK checkout has been updated, edit
the `myth_preview` dependency in the project's `code/Cargo.toml` (or the custom
manifest configured in Run settings) to point at
`<sdk-root>/demo_apps/editor/crates/preview`, then choose **Build / refresh
behaviors**. Keep the dependency name, source files, and registry code unchanged.
For a workspace-inherited dependency, update the owning workspace manifest.

The editor diagnoses the missing old path in directly declared project
dependencies before building. It does not rewrite an existing Cargo manifest or
behavior source file. Projects intentionally using an older SDK checkout can
continue using that existing path.

This directory move preserves the package name, public Rust API, protocol
version, and source implementation. Saved project and scene formats are not
changed by the SDK move.

See [Behavior components](../../../../docs/zh/editor/behavior-components.md) for project
creation, source editing, host controls, and custom rendering integration. The
editor's public modules are listed in [`src/lib.rs`](../../src/lib.rs).
