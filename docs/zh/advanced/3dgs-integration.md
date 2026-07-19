# 3D Gaussian Splatting (3DGS) Hybrid Rendering

Myth 将 3D Gaussian Splatting 作为一等渲染域接入传统多边形 PBR 管线。当前版本提供分页、编码感知的静态 Gaussian 管线，并以 PlayCanvas / SuperSplat 的 SOG v2 生态作为首个兼容目标。

## 1. Enabling the 3DGS Feature

`3dgs` 开启基础数据、PLY 加载与渲染能力；其他文件格式由独立特性控制，应用只需启用实际使用的格式：

```toml
myth-engine = {
    git = "...",
    branch = "main",
    features = ["3dgs", "gaussian-npz", "gaussian-spz", "gaussian-sog"]
}
```

| 特性 | 用途 |
| --- | --- |
| `3dgs` | Gaussian 场景组件、PLY 加载与渲染管线 |
| `gaussian-npz` | 压缩 NPZ 点云 |
| `gaussian-spz` | SPZ v4 点云 |
| `gaussian-sog` | PlayCanvas / SuperSplat 静态 SOG v2 |

## 2. 加载与渲染

通过 `AssetServer` 加载资产会立即返回句柄，解析完成后自动进入资产存储：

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
let handle = engine
    .assets
    .load_gaussian_sog_async("assets/3dgs/scene.sog")
    .await?;
```

`gaussian-sog` 接受两种静态 SOG v2 布局：

- SuperSplat 导出的单文件 `.sog` ZIP；
- 未打包的 `meta.json`，其引用的 lossless WebP/PNG 数据流会相对于元数据文件解析。本地路径与 HTTP/WASM 资产源使用同一入口。

如果字节已经在内存中，可直接调用低层解码器。所有低层 PLY、NPZ、SPZ 和 SOG 解码器现在都返回分页 `GaussianAsset`：

```rust
use std::io::Cursor;

let asset = myth::load_gaussian_sog(Cursor::new(sog_bytes))?;
let handle = engine.assets.gaussian_assets().add(asset);
```

低层 `load_gaussian_sog` 只解析打包的 `.sog`；未打包布局需要 `AssetServer` 来解析关联数据流。`gaussian_clouds`、`GaussianCloudHandle` 与 `add_gaussian_cloud` 是暂时保留的命名和句柄兼容 API，其句柄背后存储的有效载荷已经是 `GaussianAsset`。原始 `GaussianCloud` 数据需要显式通过 `GaussianAsset::from_legacy` 转换。

::: warning 必须使用高保真管线
3DGS 依赖高精度深度缓冲与后处理合成逻辑。初始化 `App` 时，应显式使用 `RenderPath::HighFidelity`。
:::

## 3. `GaussianAsset` 内存与渲染模型

各格式共享 `GaussianAsset` 的语义和页面接口，但不强求相同的物理内存布局：

| 来源 | 页面编码 | 当前保留方式 |
| --- | --- | --- |
| PLY / SPZ | `MythPackedV1` | 24 B 紧凑几何记录 + 与实际 SH degree 匹配的 f16 外观表 |
| NPZ | `MythPackedV1` | 紧凑几何记录；可在页面间共享带索引的 SH 表 |
| SOG v2 | `SogV2Native` | position 为 f32；scale/quaternion/SH0/label 保持紧凑字流，codebook/palette 跨页面共享 |

SPZ v4 的官方 SH degree 4 文件可以加载，但当前 Myth shader 最高计算 degree 3，因此加载器会发出警告并省略最高的 `l=4` band；其余 degree 0–3 数据保持不变。

默认页面包含最多 65,536 splats。渲染器为每个 encoding 选择对应的 GPU preprocess，在 GPU 上重建 quaternion、scale、covariance 和外观数据。一个场景实例的全部页面 append 到同一个 active workset，再统一排序并绘制一次；页面不会各自排序或独立混合。

原始展开的 `GaussianCloud`/`LegacyExpanded` 只用于显式的程序化兼容、参考展开和 conformance 工具。`GaussianAsset::expand_for_reference()` 会重新生成完整的约 128 B/splat CPU 结构，成本很高，不应放在正常加载或渲染路径中。

## 4. 点数、工作集与驻留边界

当前没有 SOG 特有的 100 万（native）/50 万（WASM）splat 上限。该旧限制来自已经移除的展开兼容路径，并不是 SOG v2 格式限制。静态 SOG 加载器仍会检查 archive、压缩流、图像尺寸与解码图像总字节数，以避免不受控的资源分配；这些安全预算与点数兼容上限是两回事。

渲染器另有**逐实例 active workset budget**：当前默认 native 400 万、WASM 200 万 splats，并会受设备 storage-buffer 能力进一步约束。它限制一帧内 preprocess、排序和绘制的数量，不限制资产能够解析的点数；超过预算的紧凑资产会确定性地选取均匀子集。

::: warning 当前仍是静态完整驻留
分页已经让 source upload 不再依赖单个巨型展开 buffer，但当前资产首次用于渲染时仍会上传并缓存全部 source pages。按相机请求页面、eviction、跨帧上传预算、LOD 选择和父节点回退尚未实现，因此 active workset budget 只降低每帧 scratch 与排序成本，并不等同于 out-of-core source residency。
:::

## 5. SOG v2 兼容边界

当前静态 SOG v2 加载器验证元数据版本、流尺寸、调色板与索引范围，解码 means，并让 rotation、scale、opacity、SH 和 antialias 设置进入紧凑的 `SogV2Native` 资产。自包含 `.sog` 必须实际包含所有引用流；未打包 metadata 只接受安全相对路径，不跟随绝对 URL 或 bundle 缺失项的外部回退。

官方 **Streamed SOG** 并不是“把静态 SOG 全部下载后再加载”。它还包含 LOD manifest、层级树、节点范围请求、缓存与驻留状态，将作为独立的流式资产生命周期实现。当前 `gaussian-sog` 不宣称支持这部分能力。

## 6. 混合渲染管线

Myth 的 3DGS 管线与 PBR 帧合成共享深度和色彩约定：

1. **深度遮挡：** Gaussian 光栅化读取不透明几何阶段产生的深度缓冲，使传统模型与 Gaussian 场景正确互相遮挡。
2. **色彩空间：** 线性资产直接在线性空间累积；sRGB 资产先按标准 3DGS 的源空间累积，再在合成时去预乘、转换为线性并重新预乘，之后统一进入 Bloom 和 Tone Mapping。当前同一帧的 Gaussian accumulation batch 必须使用一致的 `color_space`；若混用，运行时会警告并采用第一个可见 cloud 的设置，因此应先统一资产设置或拆分合成批次。sRGB 路径会应用资产的 `opacity_compensation` 指数。

## 下一步

- 了解静态导入、流式资产和运行时之间的边界 → [Gaussian Runtime 架构与路线](/zh/architecture/gaussian-runtime)
- 理解 3DGS 在帧中的插入位置 → [渲染路径与帧合成](/zh/architecture/rendering-pipeline)
- 在线体验 3DGS Demo → [Gallery](https://panxinmiao.github.io/myth)
