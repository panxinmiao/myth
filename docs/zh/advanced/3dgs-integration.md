# 3D Gaussian Splatting (3DGS) Hybrid Rendering

Myth 将 3D Gaussian Splatting 作为一等渲染域接入传统多边形 PBR 管线。当前版本提供可用的静态 Gaussian 管线，并以 PlayCanvas / SuperSplat 的 SOG v2 生态作为首个兼容目标。

## 1. Enabling the 3DGS Feature

`3dgs` 开启基础数据与渲染能力，各文件格式由独立特性控制，应用只需启用实际使用的格式：

```toml
myth = {
    git = "...",
    branch = "main",
    features = ["3dgs", "gaussian-npz", "gaussian-spz", "gaussian-sog"]
}
```

| 特性 | 用途 |
| --- | --- |
| `3dgs` | Gaussian 场景组件与渲染管线 |
| `gaussian-npz` | 压缩 NPZ 点云 |
| `gaussian-spz` | SPZ v4 点云 |
| `gaussian-sog` | PlayCanvas / SuperSplat 静态 SOG v2 |

## 2. 加载与渲染

通过 `AssetServer` 加载资产会立即返回句柄，解析完成后自动进入场景：

```rust
let npz_cloud = engine
    .assets
    .load_gaussian_npz("assets/3dgs/point_cloud.npz");
let spz_cloud = engine
    .assets
    .load_gaussian_spz("assets/3dgs/scene.spz");
let sog_cloud = engine
    .assets
    .load_gaussian_sog("assets/3dgs/scene.sog");

let node = scene.add_gaussian_cloud("gaussian_cloud", sog_cloud);
scene.edit_node(node).set_rotation_euler(
    std::f32::consts::FRAC_PI_2,
    0.0,
    0.0,
);
```

如需等待解析完成，可使用异步接口：

```rust
let cloud = engine
    .assets
    .load_gaussian_sog_async("assets/3dgs/scene.sog")
    .await?;
```

`gaussian-sog` 接受两种静态 SOG v2 布局：

- SuperSplat 导出的单文件 `.sog` ZIP；
- 未打包的 `meta.json`，其引用的 lossless WebP / PNG 数据流会相对于元数据文件解析。本地路径与 HTTP / WASM 资产源使用同一入口。

如果字节已经在内存中，可直接调用低层解码器：

```rust
use std::io::Cursor;

let cloud = myth::load_gaussian_sog(Cursor::new(sog_bytes))?;
let handle = engine.assets.gaussian_clouds.add(cloud);
```

低层 `load_gaussian_sog` 只解析打包的 `.sog`；未打包布局需要 `AssetServer` 来解析关联数据流。

::: warning 必须使用高保真管线
3DGS 依赖高精度深度缓冲与后处理合成逻辑。初始化 `App` 时，应显式使用 `RenderPath::HighFidelity`。
:::

## 3. SOG v2 的兼容边界

当前切片严格面向 SOG v2 静态资产：加载器验证元数据版本、流尺寸、调色板与索引范围，并解码 means、quaternions、scales、SH 和 antialias 标记。结果会转换为现有 `GaussianCloud`，因而可以复用当前场景组件和融合渲染路径。

由于当前兼容路径会把每点展开为固定 128 B，并把完整 SH 表上传到单一 storage buffer，默认预算为 native 100 万点、WASM 50 万点。自包含 `.sog` 必须实际包含所有引用流；未打包 metadata 只接受安全相对路径，不跟随绝对 URL 或 bundle 缺失项的外部回退。超大场景、极端 scale 和分块驻留属于下一阶段 runtime，而不是通过放宽静态 loader 上限解决。

官方 **Streamed SOG** 并不是“把静态 SOG 全部下载后再加载”。它还包含 LOD manifest、层级树、节点范围请求、缓存与驻留状态，将作为独立的流式资产管线实现。当前 `gaussian-sog` 不宣称支持这部分能力。

## 4. 混合渲染管线

Myth 的 3DGS 管线与 PBR 帧合成共享深度和色彩约定：

1. **深度遮挡：** Gaussian 光栅化读取不透明几何阶段产生的深度缓冲，使传统模型与 Gaussian 场景正确互相遮挡。
2. **色彩空间：** 投影、颜色转换与合成在线性空间内完成，再统一交给 Bloom 和 Tone Mapping 等后处理阶段。

## 下一步

- 了解静态导入、流式资产和运行时之间的边界 → [Gaussian Runtime 架构与路线](/zh/architecture/gaussian-runtime)
- 理解 3DGS 在帧中的插入位置 → [渲染路径与帧合成](/zh/architecture/rendering-pipeline)
- 在线体验 3DGS Demo → [Gallery](https://panxinmiao.github.io/myth)
