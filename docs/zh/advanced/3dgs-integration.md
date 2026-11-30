# Myth 中的 3D Gaussian Splatting

Myth 将 3D Gaussian Splatting（3DGS）作为与多边形 PBR 管线并列的一等渲染域。静态捕获、相机驱动的流式场景与传统几何可以共存于同一 Scene，共用深度层次与后处理链路。

本文是应用开发者的入口。请根据任务继续阅读对应指南：

- [加载、流式传输与部署 Gaussian 资产](/zh/advanced/3dgs-streaming)
- [使用 Viewer、相机构图、导航与拾取](/zh/advanced/3dgs-viewer-navigation)
- [理解 Gaussian Runtime 架构](/zh/architecture/gaussian-runtime)

MGS 制作、格式验证与规范性格式契约由独立的 [Myth Gaussian 文档](https://panxinmiao.github.io/myth-gaussian-toolchain/zh/)维护。Engine 文档只描述运行时行为和公共 API，不重复 MGS wire specification。

## 启用 Gaussian 渲染

`3dgs` feature 启用核心数据模型、PLY 加载、渲染、MGS，以及实验性 MCS Schema/range/Package bootstrap。多数应用可以从 `3dgs-full` 开始，它还包含全部受支持的 Gaussian 源格式 adapter 与 resident voxel 碰撞 companion。通用 glTF/meshopt 加载仍可通过独立的 `gltf-meshopt` feature 启用。

使用引擎源码进行验证时，将引擎添加为本地依赖，并将路径指向对应的检出目录。

```toml
[dependencies]
myth-engine = { path = "../myth-engine", features = ["3dgs-full"] }
```

需要缩小依赖面的应用可以按格式选择：

| Feature | 增加的能力 |
| --- | --- |
| `3dgs` | Gaussian 场景组件、PLY/MGS 加载、渲染与实验性 MCS range/Package bootstrap |
| `3dgs-full` | NPZ、SPZ、SOG 与 voxel 碰撞支持 |
| `3dgs-npz` | NPZ 源资产 |
| `3dgs-spz` | SPZ v4 源资产 |
| `3dgs-sog` | 静态 SOG v2 与 Streamed SOG 兼容路径 |
| `3dgs-voxel` | PlayCanvas/SplatTransform voxel 1.1 碰撞 companion |

::: warning 使用 HighFidelity 渲染路径
3DGS 依赖高精度深度与正确的后处理合成。请使用 `RenderPath::HighFidelity` 初始化 `App`。
:::

## 从 Myth 0.3 升级

| 0.3 | 0.4 |
| --- | --- |
| Cargo feature `gaussian-npz`、`gaussian-spz` | `3dgs-npz`、`3dgs-spz`，均会启用 `3dgs` |
| `GaussianCloudHandle`、`AssetServer::gaussian_clouds` | `GaussianAssetHandle`、`AssetServer::gaussian_assets` |
| `Scene::add_gaussian_cloud`、`Scene::set_gaussian_cloud` | `Scene::add_gaussian_asset`、`Scene::set_gaussian_asset` |
| `Scene::gaussian_clouds` 组件表 | `Scene::gaussian_asset(node)` 读取资产句柄，`Scene::gaussian_instance(node)` 读取实例设置 |

PLY、NPZ 和 SPZ 的加载方法名称沿用旧版。应用自行构建的 `GaussianCloud`
需先通过 `try_pack_myth_packed_v1()` 转换，再加入 `gaussian_assets`。
验证升级时可先复用相同的常驻扫描资产和相机。使用未标记坐标系的 SPZ 时，
先核对[坐标系设置](/zh/advanced/3dgs-streaming#未标记的-spz-坐标系)，再决定是否调整场景变换。

## 选择资产模型

文件扩展名只是选择的一部分。首先应确定完整源数据是否需要常驻，还是应由 Runtime 按相机需求获取相关空间区域。

| 资产模型 | 入口 | Runtime 行为 | 适用场景 |
| --- | --- | --- | --- |
| 常驻源资产 | `.ply`、`.npz`、`.spz`、`.sog`、`meta.json` | 加载完整 CPU source，再在 residency budget 内上传 GPU Page | 物体、小型场景、交换格式与对比测试 |
| Streamed SOG 兼容 | `lod-meta.json` | 先建立粗层级画面，再随相机获取完整 SOG chunk | 已有 PlayCanvas/SuperSplat 部署 |
| 原生 MGS | `.mgs`、`.myth-gaussian-stream.json` | 选择 Region 与 Representation，只获取需要的资源并原子细化 | 新的 Myth 应用与大型空间场景 |
| Gaussian Package | `.myth-gaussian.json` | 按声明的格式解析 Gaussian 视觉资产，并加载有序场景导览、companion、来源及授权信息 | 带场景导览的可部署体验 |
| Voxel companion | `.voxel.json` + `.voxel.bin`、`.voxel.zip` | 独立于视觉流式过程提供碰撞查询 | First Person 与 Point-and-Go |
| 实验性 MCS companion | Package 0.17 中的 `.mcs` | 认证有界 index，再为 coverage-driven Walk 按需解析并 pin 碰撞 Page | 需要空间流式 CPU 碰撞的大型场景 |

对于新的流式发布管线，MGS 是原生选择。Streamed SOG 继续作为兼容路径；chunk 解码后，它与 MGS 共用 GPU residency、preprocess、排序和合成阶段。

Myth 读取 MGS `0.13`，这是 MGS 1.0 Freeze Candidate 使用的线格式版本。按
[流式加载指南](/zh/advanced/3dgs-streaming)使用匹配的 Toolchain 重新烘焙较早的实验资产。

## 可移植的 Package 场景导览

Gaussian Package `0.17` 定义了可移植的场景导览契约，可绑定常驻 Gaussian 源、
Streamed SOG 源或 MGS `0.13` 视觉资产。读取 Package `0.15` 时，仍适用原有的
PlayCanvas 碰撞伴随资源契约。新文档和 Packed MCS 碰撞伴随资源要求 `0.17`。
每个 Package 都必须声明 `defaultLocale` 与 `localizations` 数组。创作内容的 locale tag
采用 `myth.portable-locale-v1`：最长 35 个 ASCII 字节，由 canonical 小写 language、
可选 Title-Case script、可选大写或数字 region，以及有界的小写 variant 构成。
extension、private-use、alias、重复 variant、非 canonical 大小写和下划线都会被拒绝。
一个 Package 最多包含 16 个 locale。解析时依次尝试精确 tag、从右向左移除 variant、
移除 region、移除 script，最后选择作者声明的默认 locale；不会调用平台 locale 服务，
也不会在已声明的 localization 内逐字段 fallback。

顶层 `views`、`markers` 与 `tours` 是完整的默认 locale Guide。每个非默认 localization
必须包含与基础 Guide 完全相同的 canonical View、Marker 和 Tour id。View 与 Tour overlay
替换显式可空的 label；Marker overlay 则替换显式可空的 label 及完整 content 序列，
其中可包含本地化纯文本、HTTPS 链接、替代文本和经过认证的静态 WebP 图片。相机、
thumbnail、anchor、reveal View、Tour repeat/stop/pacing/transition、companion 和 transform
保持语言中立，不得出现在 overlay 中。

`listedViews` 仍是公开 View 的显式顺序；它可以为空，也可以只包含按 id canonical 排列的
`views` 的一个子集，Runtime 绝不会自动插入默认 View。每个 Tour 必须声明封闭的 `none`
或 `loop` repeat 策略；每个 stop 必须声明 `1000..=60000` 范围内的整数
`dwellMilliseconds`，以及封闭的 `smooth` 或 `instant` transition。重复 stop 仍严格保留
创作顺序。这些字段是可移植的播放输入，不授权 Runtime 绕过用户显式 Play 自动开始播放。
Package 发布标识使用独立的 `v0.7` 域。对不支持的旧版 Package，从原始输入重新打包以生成
新的构建标识和摘要。未知字段、重复 id、不完整 overlay、
缺失引用、孤立 media、非 HTTPS 链接和 media 别名都会被拒绝。

可移植 media descriptor 记录 `image/webp`、解码尺寸与 resource catalog id。默认和
本地化 Marker 引用共享同一个闭合 media catalog、引用核算和限制。每个 Package 最多
包含 512 张图片和 16 MiB 编码后的导览图片；普通图片最大 2 MiB，单边不超过 2048
像素，解码像素总数不超过 4,194,304。View 缩略图必须恰好为 512×288，且最大 256 KiB。
Package resource catalog 最多包含 1024 个成员，完整 manifest 仍限制为 8 MiB。

`GaussianPackageAsset::media_bindings()` 返回 descriptor 及其已验证的相对 URI、长度与
SHA-256，但不会读取图片字节，因此 Shell 可以只延迟加载当前可见的缩略图，Gaussian
画面则独立完成 bootstrap。`listed_views()` 用于解析显式展示顺序。
`GaussianPackage::resolve_localization()` 与
`GaussianPackageAsset::resolve_localization()` 返回一个借用的、完整解析后的 Guide，同时
保留基础相机、放置和 Tour 状态。相机 handoff 仍采用 current-only schema `0.2`：它只
携带 active View 状态以及不透明的 Package recipe/build digest，因此本地化 Guide 数据
与 Package identity domain 变化都不会改变其 wire shape。active View 保留 thumbnail
引用；新捕获的 View 不得继承 thumbnail，因为相机捕获并不等于上传了 media。

Package 0.17 可以把一个 Packed MCS 0.1 collision companion 绑定到 MGS visual。
companion-level `packedIndexDigest` 只认证 Header + Metadata + Root，catalog
`byteLength` 则约束完整文件；authenticated MCS source digest 必须匹配 Package visual 的
trusted MGS root。Runtime 直接保留 authored `resourceToPackage`，不应用 legacy
PlayCanvas 绕 Y 轴 180 度 adapter。加载这类 Package 只会发布 authenticated collision
bootstrap；直接 query 的应用仍需创建并 resolve 完整 region demand，才能获得同步
snapshot。`MythCollisionWalkSession` 会为 Walk 完成该规划：排队 Package-owned 后台
demand，在必要 coverage pending 时保持 controller frame 不变，并在 authenticated
collision 上验证显式 spawn candidate。Viewer 的 rendered Gaussian pick 只提供 hint，
不会取代 MCS collision authority。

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

Gaussian pass 读取不透明几何深度，并在 Bloom 与 Tone Mapping 前完成合成。`GaussianColorSpace` 记录资产声明的 KHR display-referred Rec.709 颜色空间，`RendererSettings::gaussian_compositing_domain` 则选择逐视图的混合语义：

- `ReferenceEncoded` 保留经典 3DGS 训练流程常见的编码域混合，再将完整 Gaussian layer 解析为线性预乘 HDR。
- `LinearLight` 在 preprocess 时把 splat 转换到场景线性光域，适合强调 HDR 合成、雾效与原生 Gaussian 光照的场景。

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
- 当前浏览器 HTTP backend 面向主线程，尚不支持 Node.js 和 WebWorker 执行目标。

## 后续阅读

- Runtime 加载、LOD、预算和 HTTP 部署 → [加载与 Gaussian 流式传输](/zh/advanced/3dgs-streaming)
- Viewer 工作流、稳健构图、First Person 和拾取 → [Viewer 与导航](/zh/advanced/3dgs-viewer-navigation)
- Runtime ownership 与逐帧执行模型 → [Gaussian Runtime 架构](/zh/architecture/gaussian-runtime)
- 制作、验证和发布 MGS → [Myth Gaussian](https://panxinmiao.github.io/myth-gaussian-toolchain/zh/)
- 在线交互示例 → [Gallery](https://panxinmiao.github.io/myth/gallery/)
