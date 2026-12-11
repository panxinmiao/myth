# Myth xtask - Web Gallery 构建工具

[English](README.md)

## 环境准备

在运行构建脚本之前，请确保您的开发环境已安装以下工具链：

1. **Rust Wasm 目标**：
   ```bash
   rustup target add wasm32-unknown-unknown
   ```
2. **wasm-bindgen CLI**（用于生成 Wasm 绑定）：
   ```bash
   cargo install wasm-bindgen-cli --version 0.2.121 --locked
   ```
3. **wasm-opt**（可选，来自 Binaryen）：
   在 Release 构建中加入 `--optimize-wasm` 即可启用 `wasm-opt`。

## 使用指南

您可以在 Myth 工作区的任意目录下通过 `cargo xtask` 加上对应的子命令来执行构建任务。

### 核心命令

#### 1. 构建 Web Gallery (示例画廊)
构建带有 `[gallery]` 元数据的示例和已注册的演示应用，输出到 `dist/gallery/`。
```bash
cargo xtask build-gallery
```

在干净的 Git 检出目录中运行 `npm run gallery:build`，即可构建 Gallery 发布版，并对照源码中的示例目录和共享资源进行完整校验。构建时会复制 `examples/assets/` 下的本地文件。除上述 WebAssembly 工具外，还需要 Git、Node.js 22、Clang 和 Cargo。升级时请让 CLI 版本与 `Cargo.lock` 里的 `wasm-bindgen` 保持一致。

已有构建可用 Node.js 22 运行 `npm run gallery:check` 检查。该命令默认读取 `dist/gallery/`，也支持通过 `--only` 构建的部分示例。如需检查其他目录，运行 `node scripts/check-gallery.mjs <gallery-dir>`。加上 `--full` 可执行发布版的完整校验。

#### 2. 构建所有 Demo Apps
构建工作区中定义的独立 Demo 应用，并将其 Web 资源和 Wasm 文件打包：
```bash
cargo xtask build-apps
```

#### 3. 构建特定的 Demo App
如果您只需要构建某一个特定的 Demo 应用（例如指定的包名），请在命令后提供该应用的 `id`：
```bash
cargo xtask build-app <app_id>
```

### 可选参数

所有上述命令均支持以下附加标志位，以定制构建行为：

* **构建配置 (Profile)**
  * `--release`（默认）：使用 Release 模式编译。
  * `--debug`：使用 Debug 模式编译，跳过 `wasm-opt`，适合开发和调试。

* **指定构建目标 (--only)**
  `build-gallery --only` 依次匹配示例名、应用 ID 和包名。每次运行都会替换 Gallery 目录和清单。如需在现有目录中单独刷新一个应用，可用 `build-app`。
  ```bash
  # 仅构建名为 "hello_triangle" 的示例
  cargo xtask build-gallery --only hello_triangle
  # 仅构建含四个入口、共享一个 Wasm 模块的作品系列
  cargo xtask build-gallery --release --only studies
  ```

* **指定特性 (--features)**
  将自定义的 Rust features 传递给底层的 `cargo build`。
  ```bash
  cargo xtask build-gallery --features "some_feature"
  ```

* **Wasm 优化控制**
  您可以使用 `--optimize-wasm` 标志在 Release 构建中启用 `wasm-opt` 优化：
   ```bash
   # 使用 wasm-opt 优化构建产物
   cargo xtask build-gallery --release --optimize-wasm
   ```

## 构建流程简述

`build-gallery` 解析所选目标的元数据、检查公开 ID，并将前端和 `examples.json` 写入 Gallery 目录。只要选中任一引擎示例或使用共享资源的应用，就会复制 `examples/assets/`。Cargo 随后编译 `wasm32-unknown-unknown` 目标，再由 `wasm-bindgen` 生成 JavaScript 绑定。


## Gallery 元数据配置指南

`xtask` 通过解析文件中的元数据来决定如何构建和展示示例。要将一个新的示例或应用加入 Gallery，您需要按以下格式添加配置：

### 1. 引擎示例 (Examples)
在 `examples/` 目录下的 `.rs` 文件顶部（前48行内），使用 `//!` 文档注释块编写 TOML 格式的配置：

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
* **name**: 示例在页面上显示的名称。
* **category**: 所属分类（将按此分类进行分组）。
* **order** (可选): 排序权重，数字越小越靠前。
* **web** (可选): 是否支持 WebAssembly 构建（默认为 `true`）。
* **features** (可选): 构建此示例时需要激活的 Cargo features 列表。

### 2. 独立演示应用 (Demo Apps)
对于 `demo_apps/` 目录下的独立应用，元数据需配置在应用的 `Cargo.toml` 中：

```toml
[package.metadata.gallery]
name = "GLTF Viewer"
category = "Apps: Viewers & Tools"
description = "A full-featured GLTF model viewer."
order = 1
web = true

# 可选：如果应用包含多个展示子项 (Showcase)
[[package.metadata.gallery.showcase]]
id = "helmet"
name = "Damaged Helmet"
model = "DamagedHelmet/glTF/DamagedHelmet.gltf"
order = 1
```

### 3. 为同一个应用配置多个入口

多个 Gallery 入口可通过 `entries` 向同一应用传递不同的查询参数。例如，[studies 应用](../demo_apps/studies/Cargo.toml) 的多个场景共用一个二进制文件和一份 `web/index.html`。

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

每个 ID 在整个 Gallery 中须唯一。`params` 至少包含一对字符串键值，xtask 对其进行 URL 编码，生成形如 `./studies/index.html?scene=lantern` 的链接。每个入口可覆盖 `description`、`instructions` 和 `order`。模型查看器单独采用上面的 `showcase` 格式。依赖共享资源的应用保留 `shared_assets` 默认值 `true` 即可。

### 4. 工作区配置 (Workspace Config)
您还可以在根目录的 `Cargo.toml` 中修改构建输出路径和资源路径的默认行为：
```toml
[workspace.metadata.gallery]
dist_dir = "dist/gallery"          # 最终输出目录
frontend_dir = "demo_apps/gallery" # 前端模板目录
examples_dir = "examples"          # 示例源码目录
shared_assets_dir = "examples/assets" # 共享静态资源
```
