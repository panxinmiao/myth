# Myth xtask - Web Gallery Build Tool

[中文](README_zh.md)

## Prerequisites

Before running the build scripts, please ensure you have the following toolchains installed in your development environment:

1. **Rust Wasm Target**:
   ```bash
   rustup target add wasm32-unknown-unknown
   ```
2. **wasm-bindgen CLI** (for generating JS/Wasm bindings):
   ```bash
   cargo install wasm-bindgen-cli --version 0.2.121 --locked
   ```
3. **wasm-opt** (Optional, from Binaryen):
   Pass `--optimize-wasm` to use `wasm-opt` on a release build.

## Usage Guide

You can run these build tasks from anywhere within the Myth workspace using `cargo xtask` followed by the appropriate subcommand.

### Core Commands

#### 1. Build Web Gallery (Examples)
Builds examples with a `[gallery]` block and registered demo apps into `dist/gallery/`.
```bash
cargo xtask build-gallery
```

For a release, run `npm run gallery:build` from a clean Git checkout. This builds the Gallery and runs the full check against the source catalog and shared assets. It requires Git, Node.js 22, Clang, Cargo and the WebAssembly tools above. Match the CLI version to `wasm-bindgen` in `Cargo.lock` when upgrading.

A complete release build of the Gallery includes only Git-tracked files under `examples/assets/`. This keeps local downloads such as the optional Bistro model out of the published files. Debug builds, `--only` and standalone app builds can still use local assets. Add any new shared files intended for release to Git before running the full build.

The [Gallery workflow](../.github/workflows/gallery.yml) remaps the runner's home and checkout paths in Rust diagnostics. To use the same settings for a public build from the checkout root in a POSIX shell, run

```bash
export CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS="--remap-path-prefix=$HOME=/user --remap-path-prefix=$PWD=/myth"
npm run gallery:build
```

If you already set `RUSTFLAGS` or `CARGO_ENCODED_RUSTFLAGS`, add the mappings there. Use the encoded form for paths containing spaces. Release builds also strip the Wasm `name` and `producers` sections. Debug builds retain them for troubleshooting.

To check an existing build with Node.js 22, run `npm run gallery:check`. It reads `dist/gallery/` and accepts partial builds made with `--only`. For another directory, use `node scripts/check-gallery.mjs <gallery-dir>`. Add `--full` for the release check.

#### 2. Build All Demo Apps
Builds all standalone demo applications defined in the workspace and packages their web resources and Wasm files:
```bash
cargo xtask build-apps
```

#### 3. Build a Specific Demo App
If you only need to build a single demo application, provide its `id` (or package name) after the command:
```bash
cargo xtask build-app <app_id>
```

### Optional Flags

All of the commands above support the following flags to customize the build behavior:

* **Build Profile**
  * `--release` (Default): Compiles in Release mode.
  * `--debug`: Compiles in Debug mode and skips `wasm-opt`. Recommended for faster iterations during development.

* **Target Filtering (--only)**
  `build-gallery --only` first looks up an example, then an app ID, then a package. Each invocation replaces the Gallery output, including the manifest. Use `build-app` to refresh just one app in place.
  ```bash
  # Only build the "hello_triangle" example
  cargo xtask build-gallery --only hello_triangle
  # Build the Gallery with all four studies and one shared Wasm module
  cargo xtask build-gallery --release --only studies
  ```

* **Custom Features (--features)**
  Pass custom Rust features down to the underlying `cargo build` command.
  ```bash
  cargo xtask build-gallery --features "some_feature"
  ```

* **Wasm Optimization Control**
  You can enable `wasm-opt` in release builds using the `--optimize-wasm` flag:
   ```bash
   # Build in release mode with wasm-opt optimization
   cargo xtask build-gallery --release --optimize-wasm
   ```

## Build Pipeline Overview

`build-gallery` resolves the selected metadata, checks the public IDs, and stages the frontend in the Gallery directory. It copies `examples/assets/` when the selection contains any example or an app that uses shared assets. Cargo builds the web targets for `wasm32-unknown-unknown`, then `wasm-bindgen` generates the JavaScript bindings. The `examples.json` manifest maps each web example to its player.

### Shared example players

The Gallery groups web examples by dependency needs. A link such as `viewer.html?example=hello_triangle` still selects one example. The viewer looks up its `bundle` in `examples.json`, imports `wasm/<bundle>/player.js`, and the player starts the requested example. A second example in the same group can reuse the cached JavaScript and `player_bg.wasm`. Each viewer creates its own engine instance and loads its own assets.

The bundle directory includes a content fingerprint. Serve the directory with cacheable headers and keep `examples.json` fresh. Publish the manifest and its referenced files together. For local iteration, `--only hello_triangle` builds a player containing just that example. Standalone apps retain their own launch pages and packages.

### Gallery previews and local commands

Open `/gallery/` to browse without starting a WebGPU player. Use `?example=hello_triangle` to launch an entry directly. The catalog keeps the topic, search, view and language in the URL, for example `?topic=materials&q=pbr&view=list&lang=en`.

For a preview, add a real 16:10 capture at `demo_apps/gallery/previews/<id>.webp` (typically 640 × 400) and credit third-party assets in `demo_apps/gallery/credits.html`. The manifest includes `preview` only when the file exists. Without it the catalog draws a line illustration. Titles, search aliases and featured works live in `collection.js`.

`native_command` is generated from the Cargo target, features and supported arguments. Run it from the workspace root. When adding an app with query parameters, map them to the actual desktop arguments in `build_manifest_entries` before exposing a copyable command.

## Gallery Metadata Configuration Guide

The `xtask` script relies on metadata to discover, categorize, and build items for the gallery. To add a new example or demo app to the gallery, you need to provide the appropriate metadata.

### 1. Engine Examples
Add a TOML block using `//!` module doc comments within the first 48 lines of the example source file in `examples/`. The player compiles each web example as a Rust module. Use `#[myth::main]` on its entry point and refer to local helpers with module-relative paths.

```rust
//! [gallery]
//! name = "Hello Triangle"
//! category = "Foundations"
//! description = "Minimal textured triangle that exercises the core render path."
//! order = 100
//! web = true
//! features = ["some_optional_feature"]

#[myth::main]
fn main() {
    // ...
}
```
* **name**: The display name in the gallery.
* **category**: The group under which this example will be listed.
* **order** (Optional): Sorting priority (lower numbers appear first).
* **web** (Optional): Whether it supports WebAssembly target (defaults to `true`).
* **features** (Optional): A list of Cargo features required to build this example.
* **bundle** (Optional): Override the inferred player group, for example `//! bundle = "models"` for a material demo that loads a glTF model. The group shares the combined Cargo features of its examples, so keep heavy dependencies out of the basic player.

By default, examples requiring `3dgs` features use the `gaussian` player. Materials, Post Effects, Animation and Lighting & GI use `materials`, `effects`, `models` and `lighting` respectively. Other examples use `basic`.

Explicit group names take precedence. For example, [Procedural Ocean](../examples/procedural_ocean.rs) and [Area Lights](../examples/area_lights.rs) both select `egui` so the basic and lighting players can skip the extra UI code. The [NPZ example](../examples/gaussian_splatting.rs) uses `gaussian_basic` to avoid downloading the full viewer and its other format readers. Changing the player group leaves the public ID and the native `cargo run --example` command intact.

### 2. Demo Apps
For standalone crates in the `demo_apps/` directory, define the metadata in the app's `Cargo.toml`:

```toml
[package.metadata.gallery]
name = "GLTF Viewer"
category = "Apps: Viewers & Tools"
description = "A full-featured GLTF model viewer."
order = 1
web = true

# Optional: If the app features multiple specific showcase items
[[package.metadata.gallery.showcase]]
id = "helmet"
name = "Damaged Helmet"
model = "DamagedHelmet/glTF/DamagedHelmet.gltf"
order = 1
```

### 3. Multiple entries for one app

Use `entries` when several Gallery links open the same app with different query parameters. For example, the [studies app](../demo_apps/studies/Cargo.toml) uses one binary and one `web/index.html` page.

```toml
[package.metadata.gallery]
name = "Lightborne"
category = "Lightborne"
description = "Interactive light studies"
shared_assets = false

[[package.metadata.gallery.entries]]
id = "lantern"
name = "Lantern Drift"
params = { scene = "lantern" }

[[package.metadata.gallery.entries]]
id = "meridian"
name = "Meridian"
params = { scene = "meridian" }
```

Each ID must be unique across the Gallery. A nonempty `params` table supplies string keys and values, which xtask URL-encodes to produce links such as `./studies/index.html?scene=lantern`. Each entry may override `description`, `instructions` and `order`. Model viewers use the separate `showcase` format above. Leave `shared_assets` at its default of `true` for apps that read shared assets.

### 4. Workspace Configuration
You can customize the directory structures by adding the following block to the root `Cargo.toml`:
```toml
[workspace.metadata.gallery]
dist_dir = "dist/gallery"          # Output directory
frontend_dir = "demo_apps/gallery" # Frontend UI template directory
examples_dir = "examples"          # Path to examples
shared_assets_dir = "examples/assets" # Path to shared assets
```
