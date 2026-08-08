# Myth 中的 3D Gaussian Splatting

Myth 将 3D Gaussian Splatting（3DGS）作为与多边形 PBR 管线并列的一等渲染域。静态捕获、相机驱动的流式场景与传统几何可以共存于同一 Scene，共用深度层次与后处理链路。

本文是应用开发者的入口。请根据任务继续阅读对应指南：

- [加载、流式传输与部署 Gaussian 资产](/zh/advanced/3dgs-streaming)
- [使用 Viewer、相机构图、导航与拾取](/zh/advanced/3dgs-viewer-navigation)
- [添加基于代理网格的 Relighting](/zh/advanced/3dgs-relighting)
- [理解 Gaussian Runtime 架构](/zh/architecture/gaussian-runtime)

MGS 制作、格式验证与规范性格式契约由独立的 [Myth Gaussian 文档](https://panxinmiao.github.io/myth-gaussian-toolchain/zh/)维护。Engine 文档只描述运行时行为和公共 API，不重复 MGS wire specification。

## 启用 Gaussian 渲染

`3dgs` feature 启用核心数据模型、PLY 加载和渲染路径。多数应用可以从 `3dgs-full` 开始，它还包含全部受支持的源格式 adapter、voxel 碰撞 companion，以及代理工作流需要的 glTF/meshopt 能力：

```toml
myth-engine = {
    git = "...",
    branch = "main",
    features = ["3dgs-full"]
}
```

需要缩小依赖面的应用可以按格式选择：

| Feature | 增加的能力 |
| --- | --- |
| `3dgs` | Gaussian 场景组件、PLY/MGS 加载与渲染 |
| `3dgs-full` | NPZ、SPZ、SOG、voxel 碰撞与 glTF/meshopt 代理支持 |
| `3dgs-npz` | NPZ 源资产 |
| `3dgs-spz` | SPZ v4 源资产 |
| `3dgs-sog` | 静态 SOG v2 与 Streamed SOG 兼容路径 |
| `3dgs-voxel` | PlayCanvas/SplatTransform voxel 1.1 碰撞 companion |

::: warning 使用 HighFidelity 渲染路径
3DGS 依赖高精度深度与正确的后处理合成。请使用 `RenderPath::HighFidelity` 初始化 `App`。
:::

## 选择资产模型

文件扩展名只是选择的一部分。首先应确定完整源数据是否需要常驻，还是应由 Runtime 按相机需求获取相关空间区域。

| 资产模型 | 入口 | Runtime 行为 | 适用场景 |
| --- | --- | --- | --- |
| 常驻源资产 | `.ply`、`.npz`、`.spz`、`.sog`、`meta.json` | 加载完整 CPU source，再在 residency budget 内上传 GPU Page | 物体、小型场景、交换格式与对比测试 |
| Streamed SOG 兼容 | `lod-meta.json` | 先建立粗层级画面，再随相机获取完整 SOG chunk | 已有 PlayCanvas/SuperSplat 部署 |
| 原生 MGS | `.mgs`、`.myth-gaussian-stream.json` | 选择 Region 与 Representation，只获取需要的资源并原子细化 | 新的 Myth 应用与大型空间场景 |
| Gaussian Package | `.myth-gaussian.json` | 将 MGS 画面与作者视角、companion、provenance 和法律元数据一同解析 | 可部署的完整体验，而不只是视觉资产 |
| Voxel companion | `.voxel.json` + `.voxel.bin`、`.voxel.zip` | 独立于视觉流式过程提供碰撞查询 | First Person 与 Point-and-Go |

对于新的流式发布管线，MGS 是原生选择。Streamed SOG 继续作为兼容路径；chunk 解码后，它与 MGS 共用 GPU residency、preprocess、排序和合成阶段。

当前 MGS 契约仍处于预发布阶段，并且只支持当前 Schema。Runtime 会有意拒绝较早的实验产物；应使用匹配的 Toolchain 重新 cook，而不是依赖遗留 decoder 路径。

## 最小加载示例

对于常驻格式，`AssetServer` 会立即返回 handle，解析完成后自动将资产放入 storage：

```rust
let cloud = engine
    .assets
    .load_gaussian_spz("assets/3dgs/object.spz");

let node = scene.add_gaussian_asset("gaussian_object", cloud);
scene.edit_node(node).set_rotation_euler(
    std::f32::consts::FRAC_PI_2,
    0.0,
    0.0,
);
```

当应用必须等待经过验证且可绘制的 bootstrap 时，应使用异步 MGS 或 Package 入口：

```rust
let cloud = engine
    .assets
    .load_myth_gaussian_stream_async("assets/3dgs/city.mgs")
    .await?;
let node = scene.add_gaussian_asset("city", cloud);
```

对于流式资产，“加载完成”表示初始可绘制 closure 已就绪，并不表示所有作者层级都已下载。Package 加载、HTTP Range 要求、cache policy 和 presentation telemetry 见[加载与 Gaussian 流式传输](/zh/advanced/3dgs-streaming)。

## 一条渲染路径，多种源生命周期

`GaussianAsset` 为 renderer 提供统一的语义和分页接口，但不会强迫所有源格式进入同一种展开后的 CPU 布局。各格式 adapter 保留适合自身的紧凑 Page，renderer 则在 GPU 上准备 covariance 和 appearance。

对于每个视图，语义兼容的 Gaussian instance 会进入同一个 workset，共用一次 point-global 深度排序和一次 indirect draw。持久化的 GPU source Page 与相机相关的瞬态 workset 相互独立，因此加载大型资产并不意味着每帧都要处理其中所有 splat。

Gaussian pass 读取不透明几何深度，并在 Bloom 与 Tone Mapping 前完成合成。`GaussianAppearanceEncoding` 记录拟合后源颜色的编码方式，`RendererSettings::gaussian_compositing_domain` 则选择逐视图的混合语义：

- `ReferenceEncoded` 保留经典 3DGS 训练流程常见的编码域混合，再将完整 Gaussian layer 解析为线性预乘 HDR。
- `LinearLight` 在 preprocess 时把 splat 转换到场景线性光域，适合强调 HDR 合成、雾效与 Relighting 的场景。

两种模式都保持一个全局排序的 Gaussian workset。Compositing domain 是 view contract，而不是按资产拆分排序的理由。

## 资源预算

加载点数、被选中的 workset、GPU residency 和流式 CPU cache 是彼此独立的限制。一个场景可以包含远多于当前视图实际处理数量的 splat。

多数应用应从平台感知的 preset 开始：

```rust
engine.apply_gaussian_runtime_preset(GaussianRuntimePreset::Balanced);
```

`Performance`、`Balanced` 和 `Quality` 只调整 Gaussian 质量与资源预算。高级应用可以在此基础上覆盖 `RendererSettings::gaussian_workset`、`RendererSettings::gaussian_residency`、`RendererSettings::gaussian_lod` 或 `AssetServer` 的流式资源策略。

比较格式时，应固定相机、viewport、preset、budget strategy 和 workset 上限。质量策略可能把空间裁剪节省出的容量重新用于更多可见细节；这代表不同的采样密度，而不是 codec overhead。[流式指南](/zh/advanced/3dgs-streaming)列出了默认预算和相关统计接口。

## 当前边界

- 常驻 PLY、NPZ、SPZ 和 SOG 在加载后保留完整 CPU source；需要 out-of-core 生命周期时应使用 MGS 或 Streamed SOG。
- `ReferenceEncoded` 保留 Gaussian layer 内的训练式混合，但不等同于在任意 HDR 背景上执行精确的最终 display-referred gamma 混合。
- Point-and-Go 使用直线 steering，不提供 navmesh pathfinding。
- Visual picking 当前只报告 Gaussian coverage，不返回不透明 mesh hit。
- Relighting 当前面向一个 Scene/main view；多相机、XR 与自动代理配对是独立的后续能力。
- 当前浏览器 HTTP backend 面向主线程，尚不支持 Node.js 和 WebWorker 执行目标。

## 后续阅读

- Runtime 加载、LOD、预算和 HTTP 部署 → [加载与 Gaussian 流式传输](/zh/advanced/3dgs-streaming)
- Viewer 工作流、稳健构图、First Person 和拾取 → [Viewer 与导航](/zh/advanced/3dgs-viewer-navigation)
- 使用代理网格为捕获场景增加光照 → [Gaussian Relighting](/zh/advanced/3dgs-relighting)
- Runtime ownership 与逐帧执行模型 → [Gaussian Runtime 架构](/zh/architecture/gaussian-runtime)
- 制作、验证和发布 MGS → [Myth Gaussian](https://panxinmiao.github.io/myth-gaussian-toolchain/zh/)
- 在线交互示例 → [Gallery](https://panxinmiao.github.io/myth/gallery/)
