# 3D Gaussian Splatting (3DGS) Hybrid Rendering

Myth 将 3D Gaussian Splatting 作为一等渲染域接入传统多边形 PBR 管线。当前版本提供分页、编码感知并具有持久 GPU source-page 驻留的静态 Gaussian 管线，以 PlayCanvas / SuperSplat 的 SOG v2 生态作为首个兼容目标。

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

默认页面包含最多 65,536 splats。渲染器为每个 encoding 选择对应的 GPU preprocess，在 GPU 上重建 quaternion、scale、covariance 和外观数据。一个场景实例本帧可用的驻留页面 append 到同一个 active workset，再统一排序并绘制一次；页面不会各自排序或独立混合。满足设备限制的 fully-active indexed `MythPackedV1` 小资产可把多个 CPU 页面合并成一个物理 GPU 上传/驻留单元，以保留快速路径。

原始展开的 `GaussianCloud`/`LegacyExpanded` 只用于显式的程序化兼容、参考展开和 conformance 工具。`GaussianAsset::expand_for_reference()` 会重新生成完整的约 128 B/splat CPU 结构，成本很高，不应放在正常加载或渲染路径中。

## 4. 点数、工作集与驻留边界

当前没有 SOG 特有的 100 万（native）/50 万（WASM）splat 上限。该旧限制来自已经移除的展开兼容路径，并不是 SOG v2 格式限制。静态 SOG 加载器仍会检查 archive、压缩流、图像尺寸与解码图像总字节数，以避免不受控的资源分配；这些安全预算与点数兼容上限是两回事。

渲染器另有**逐实例 active workset budget**：当前默认 native 400 万、WASM 200 万 splats，并会受设备 storage-buffer 能力进一步约束。它限制一帧内 preprocess、排序和绘制的数量，不限制资产能够解析的点数；超过预算的紧凑资产会确定性地选取均匀子集。

::: info 静态页面驻留不等于 Streamed SOG
可见实例的 source pages 会按页面中心到相机的距离近优先请求，缺页受跨帧上传预算约束；预算推迟的页面本帧不参与 preprocess，并在后续成功提交的帧中继续补齐。当前只有 instance visibility gate，没有 page-frustum culling、projected-error LOD 或父节点回退。CPU 仍完整持有静态 `GaussianAsset`，可见资产的全部页面最终仍会被请求。
:::

`RendererSettings::gaussian_residency` 提供两个独立配置：持久 compact GPU source buffer 的 soft budget，以及每提交帧的 source upload byte budget。默认值如下：

| 目标 | GPU source soft budget | 每提交帧 upload budget |
| --- | ---: | ---: |
| Native | 512 MiB | 64 MiB |
| WASM | 192 MiB | 16 MiB |

第一个合法上传单元即使大于逐帧 byte budget 也允许前进，避免大页面永久停滞。经过时间的 TTL 始终会回收过期单元；另外，超过 soft high watermark 后，确定性 LRU 会向 75% low watermark 驱逐本次提交未使用的驻留单元。当前 submitted working set 不会为满足 soft budget 而被丢弃，因此可能暂时处于 over-budget 状态。共享 SH table、SOG codebook/palette 的物理 buffer 只计算一次 source bytes。

驻留变更是提交事务：source replacement、upload、last-used age、eviction 和统计只在 queue submission 成功后发布，放弃的 graph attempt 或失败的 surface acquisition 不会污染持久状态。`Renderer::gaussian_residency_stats()` 可读取最近一次成功提交的 resident/requested/miss/uploaded/deferred/evicted residency units 与 source bytes。一个单元通常对应一个 CPU 页面；fully-active indexed `MythPackedV1` 会把多个 CPU 页面合并为一个单元。resident/evicted bytes 是物理 buffer 去重后的精确值，request/miss/upload/deferred bytes 是预算计费估算；这些统计不包含输入 archive、解码峰值、allocator slack 或 transient active workset。

Gaussian scene instance 的 handle、visibility 和 world matrix 由 `PersistentRenderWorld` 根据 Scene mutation 增量维护，并随 dormant scene domain 保留。因此没有 mutation 的静态暖帧不再扫描 `scene.gaussian_clouds`；Scene 仍是唯一权威，RenderWorld 不持有 Gaussian 资产内容或版本。

## 5. SOG v2 兼容边界

当前静态 SOG v2 加载器验证元数据版本、流尺寸、调色板与索引范围，解码 means，并让 rotation、scale、opacity、SH 和 antialias 设置进入紧凑的 `SogV2Native` 资产。自包含 `.sog` 必须实际包含所有引用流；未打包 metadata 只接受安全相对路径，不跟随绝对 URL 或 bundle 缺失项的外部回退。

官方 **Streamed SOG** 并不是“把静态 SOG 全部下载后再加载”。当前 `gaussian-sog` 只复用静态格式解码和已落地的 GPU 页面驻留；它尚未实现 `lod-meta.json`、层级树、range/subresource fetch、请求取消/重试/去重、CPU 节点缓存、空间节点选择或 LOD/父节点回退。这些能力将在独立的流式资产生命周期中实现。

## 6. 混合渲染管线

Myth 的 3DGS 管线与 PBR 帧合成共享深度和色彩约定：

1. **深度遮挡：** Gaussian 光栅化读取不透明几何阶段产生的深度缓冲，使传统模型与 Gaussian 场景正确互相遮挡。
2. **色彩空间：** 线性资产直接在线性空间累积；sRGB 资产先按标准 3DGS 的源空间累积，再在合成时去预乘、转换为线性并重新预乘，之后统一进入 Bloom 和 Tone Mapping。当前同一帧的 Gaussian accumulation batch 必须使用一致的 `color_space`；若混用，运行时会警告并采用第一个可见 cloud 的设置，因此应先统一资产设置或拆分合成批次。sRGB 路径会应用资产的 `opacity_compensation` 指数。

## 下一步

- 了解静态导入、流式资产和运行时之间的边界 → [Gaussian Runtime 架构与路线](/zh/architecture/gaussian-runtime)
- 理解 3DGS 在帧中的插入位置 → [渲染路径与帧合成](/zh/architecture/rendering-pipeline)
- 在线体验 3DGS Demo → [Gallery](https://panxinmiao.github.io/myth)
