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

在干净的 Git 检出目录中运行 `npm run gallery:build`，即可构建 Gallery 发布版，并对照源码中的示例目录和共享资源进行完整校验。除上述 WebAssembly 工具外，还需要 Git、Node.js 22、Clang 和 Cargo。升级时请让 CLI 版本与 `Cargo.lock` 里的 `wasm-bindgen` 保持一致。

完整的 Gallery 发布版只打包 `examples/assets/` 下已由 Git 跟踪的文件，避免将本地下载的 Bistro 模型等可选资源带入站点。Debug、`--only` 和独立应用构建仍可使用本地资源。若新增了需要公开发布的共享文件，请在完整构建前将其纳入 Git。

[Gallery 工作流](../.github/workflows/gallery.yml)会将 Rust 诊断信息中的用户目录和仓库路径替换为通用路径。本地公开发布时，可在仓库根目录的 POSIX shell 中按相同方式构建。

```bash
export CARGO_TARGET_WASM32_UNKNOWN_UNKNOWN_RUSTFLAGS="--remap-path-prefix=$HOME=/user --remap-path-prefix=$PWD=/myth"
npm run gallery:build
```

如果已设置 `RUSTFLAGS` 或 `CARGO_ENCODED_RUSTFLAGS`，请将映射参数追加到已有变量中。路径含空格时使用编码形式。Release 构建还会移除 Wasm 的 `name` 和 `producers` 段，Debug 构建保留这两段以便排查问题。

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

`build-gallery` 解析所选目标的元数据、检查公开 ID，并将前端写入 Gallery 目录。只要选中任一引擎示例或使用共享资源的应用，就会复制 `examples/assets/`。Cargo 随后编译 `wasm32-unknown-unknown` 目标，再由 `wasm-bindgen` 生成 JavaScript 绑定。`examples.json` 记录每个 Web 示例对应的播放器。

### 示例共享播放器

Gallery 根据依赖给 Web 示例分组。以 `viewer.html?example=hello_triangle` 为例，查看器先从 `examples.json` 查出该示例的 `bundle`，再加载 `wasm/<bundle>/player.js`。播放器根据链接中的示例 ID 启动指定场景。打开同组的另一个示例时，浏览器可以复用缓存中的 JavaScript 和 `player_bg.wasm`。每个查看器仍会创建独立的引擎实例，按需加载自己的场景资源。

播放器目录名包含内容指纹。部署时可为这些目录设置缓存，确保 `examples.json` 能及时更新，并将清单和它引用的文件一同发布。本地调试可用 `--only hello_triangle` 构建仅包含该示例的播放器。独立演示应用仍使用各自的页面和包。

### 示例预览与本地命令

打开 `/gallery/` 即可浏览目录，点进示例才会启动 WebGPU。用 `?example=hello_triangle` 直达场景。分类、搜索、视图和语言会保存在网址里，例如 `?topic=materials&q=pbr&view=list&lang=zh`。

要添加预览图，请将示例的实际渲染画面保存到 `demo_apps/gallery/previews/<id>.webp`。建议使用 640 × 400 或其他 16:10 分辨率，并在 `demo_apps/gallery/credits.html` 中注明第三方素材来源。文件存在时，清单才会包含 `preview`。没有截图时，目录使用线条插画。中文标题、搜索别名和推荐顺序在 `collection.js` 中维护。

构建工具根据 Cargo 目标、特性和支持的参数生成 `native_command`，在仓库根目录执行即可。为带查询参数的新应用提供复制命令时，请先在 `build_manifest_entries` 中将参数映射到实际的桌面端入口。

## Gallery 元数据配置指南

`xtask` 通过解析文件中的元数据来决定如何构建和展示示例。要将一个新的示例或应用加入 Gallery，您需要按以下格式添加配置：

### 1. 引擎示例 (Examples)
在 `examples/` 目录下的示例源码前 48 行内，使用 `//!` 文档注释块编写 TOML 格式的配置。播放器将每个 Web 示例作为 Rust 模块编译，请用 `#[myth::main]` 标注入口函数，并用模块相对路径引用示例内部的辅助代码。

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
* **name**: 示例在页面上显示的名称。
* **category**: 所属分类（将按此分类进行分组）。
* **order** (可选): 排序权重，数字越小越靠前。
* **web** (可选): 是否支持 WebAssembly 构建（默认为 `true`）。
* **features** (可选): 构建此示例时需要激活的 Cargo features 列表。
* **bundle** (可选): 手动指定播放器分组。例如，加载 glTF 模型的材质示例可以写 `//! bundle = "models"`。同组示例会启用各自所需 Cargo 特性的并集，建议将依赖较大的示例放到对应的专用组中。

默认情况下，依赖 `3dgs` 系列特性的示例归入 `gaussian` 组。Materials、Post Effects、Animation 和 Lighting & GI 四个分类依次对应 `materials`、`effects`、`models` 和 `lighting`，其余示例归入 `basic`。

手动分组优先。例如，[程序化海洋](../examples/procedural_ocean.rs)和[面光源](../examples/area_lights.rs)都指定使用 `egui` 组，让基础和光照示例无需加载额外的界面代码。[NPZ 示例](../examples/gaussian_splatting.rs)使用 `gaussian_basic`，可省去完整查看器和其他格式的解码代码。调整分组后，公开链接中的 ID 和原生端的 `cargo run --example` 命令都保持不变。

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
