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

For a release, run `npm run gallery:build` from a clean Git checkout. This builds the Gallery and runs the full check against the source catalog and shared assets. The build copies local files from `examples/assets/`. It requires Git, Node.js 22, Clang, Cargo and the WebAssembly tools above. Match the CLI version to `wasm-bindgen` in `Cargo.lock` when upgrading.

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

`build-gallery` resolves the selected metadata, checks the public IDs, and stages the frontend and `examples.json` in the Gallery directory. It copies `examples/assets/` when the selection contains any example or an app that uses shared assets. Cargo builds the web targets for `wasm32-unknown-unknown`, then `wasm-bindgen` generates the JavaScript bindings.

## Gallery Metadata Configuration Guide

The `xtask` script relies on metadata to discover, categorize, and build items for the gallery. To add a new example or demo app to the gallery, you need to provide the appropriate metadata.

### 1. Engine Examples
For single-file examples located in the `examples/` directory, add a TOML block using `//!` module doc comments at the top of the `.rs` file (within the first 48 lines):

```rust
//! [gallery]
//! name = "Hello Triangle"
//! category = "Foundations"
//! description = "Minimal textured triangle that exercises the core render path."
//! order = 100
//! web = true
//! features = ["some_optional_feature"]

fn main() {
    // ...
}
```
* **name**: The display name in the gallery.
* **category**: The group under which this example will be listed.
* **order** (Optional): Sorting priority (lower numbers appear first).
* **web** (Optional): Whether it supports WebAssembly target (defaults to `true`).
* **features** (Optional): A list of Cargo features required to build this example.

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
