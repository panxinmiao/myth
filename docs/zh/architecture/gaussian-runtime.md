# Gaussian Runtime 架构与路线

Myth 的近期目标是先做出高质量、可测量、可流式扩展的 Gaussian runtime，再由第二种神经表示检验并提炼通用抽象。当前里程碑已经把静态格式入口和渲染路径迁移到分页、编码感知的 `GaussianAsset`；Myth 不会为了覆盖尚未实现的表示而提前发布笼统的 `Neural*` 公共 API。

## 1. 架构边界

格式语义、内存编码和 GPU 运行时是三个不同的变化轴。当前数据流如下：

```mermaid
flowchart TB
    A["PLY · NPZ · SPZ 适配器"] --> B["MythPackedV1 pages"]
    C["静态 SOG v2 适配器"] --> D["SogV2Native pages"]
    E["显式兼容/参考工具"] --> F["LegacyExpanded page"]
    B --> G["GaussianAsset<br/>语义元数据 + 编码感知页面"]
    D --> G
    F --> G
    G --> H["编码专用 GPU preprocess"]
    H --> I["每实例共享 active workset<br/>统一排序与一次 draw"]
    J["未来 Streamed SOG<br/>manifest · tree · range fetch"] --> K["持久页面驻留 · LOD · eviction"]
    K --> H
```

### Source-format 与物理编码层

格式适配器负责字节获取、版本和边界验证、解量化以及语义转换，但不再把所有格式强制展开为同一个 128 B/splat CPU 结构。当前所有静态加载器都直接产生 `GaussianAsset`，默认页面大小为 65,536 splats：

- PLY、NPZ 和 SPZ 使用 Myth 自有的 `MythPackedV1`。几何记录保存 f32 position、压缩 quaternion 以及 f16 scale/opacity；SH 使用与实际 degree 匹配的独立表，NPZ 还可让页面共享带索引的 SH 表。
- SOG 使用 `SogV2Native`。CPU 只把 position 解码为 f32，scale、quaternion、SH0 和高阶 SH label 继续保持紧凑字流，codebook 与 SH palette 在页面间共享。

这样，文件格式仍可拥有适合自身的物理布局，而渲染层只依赖页面元数据和受支持的 encoding。SOG 兼容以官方 PlayCanvas / SuperSplat 产物和 conformance fixture 为准；Myth 无需复制 JavaScript 对象模型或把 SOG 定义成全引擎的内部格式。

按编码载荷计算（不含少量页面元数据和 allocator slack），直接索引的 `MythPackedV1` 在 SH degree 0/1/2/3 下分别为 32/48/80/120 B/splat，而旧展开结构固定约 128 B/splat；因此 degree 3 的 PLY/SPZ 当前只是小幅下降，低 degree 资产下降更明显。带共享外观的 NPZ 为约 `28 × N + SH-stride × K` 字节。SOG degree 0/高阶页面分别为 24/28 B/splat，再加一次共享 codebook/palette，因而大型 SOG 通常能获得最大的收益。`GaussianAsset::resident_source_bytes()` 报告并去重这些编码载荷，但不包含输入 archive、图像解码峰值、上传 staging 或每帧 GPU workset，不能把它当作进程总 RAM/VRAM。

### `GaussianAsset` 与显式 legacy 路径

`GaussianAsset` 是当前运行时资产边界：它统一保存点数、包围盒、SH degree、渲染设置和有序页面，同时允许每个页面选择物理编码。页面是上传与未来驻留管理的单位，不是独立的透明度域。

原始展开的 `GaussianCloud` 仍保留，用于程序化 legacy 数据、兼容工具和语义回归。它只能通过 `LegacyExpanded` 显式接入；`GaussianAsset::expand_for_reference()` 也只面向 conformance、导出或调试。该转换会重新创建完整的约 128 B/splat CPU 数据，不是加载器或正常渲染路径的一部分。

场景与句柄 API 暂时仍保留 `GaussianCloudHandle`、`gaussian_clouds` 和 `add_gaussian_cloud` 等命名与句柄兼容入口，但其资产存储中的有效载荷已经是 `GaussianAsset`。已有的原始 `GaussianCloud` 数据需显式调用 `GaussianAsset::from_legacy` 转换。

### GPU preprocess 与 active workset

渲染器按页面上传并缓存 source buffers，按 `LegacyExpanded`、`MythPackedV1` 或 `SogV2Native` 选择对应的 GPU preprocess。紧凑格式的 quaternion、scale、covariance 和外观数据在 GPU 上展开为当前帧需要的 `Splat2D`。

同一场景实例的所有页面会依次 append 到一个共享 active workset，之后统一进行一次深度排序和一次 draw；页面不会各自排序或独立混合。这个工作集有单独的逐实例上限：当前默认 native 为 400 万、WASM 为 200 万 splats，并会进一步受设备 storage-buffer 限制约束。超过预算的紧凑资产会在 preprocess 前选择确定、均匀的子集。

当前排序域仍以场景实例为边界：多个相互重叠的 Gaussian 实例会按实例包围盒中心排序，但不会把各实例的 splats 合并成一个逐点全局深度序。单实例与单资产分页的透明度顺序是正确的；跨实例深度交错可能出现混合顺序伪影，后续会随全局 Gaussian render domain 一并解决。

这个 **active workset budget 不是文件格式或加载点数上限**。例如，多于 400 万点的 SOG 可以通过静态加载器完成解析，但单个 native 实例在一帧中最多 preprocess、排序和绘制预算允许的点数。

### 当前静态驻留限制

分页已经消除了“一个展开 CPU 向量 + 一个 source buffer”的 ABI，但当前版本仍是静态完整驻留：资产首次用于渲染时，其所有 source pages 都会上传并缓存在 GPU，尚未实现按相机请求、页面 eviction、跨帧上传预算或 LOD 父节点回退。active workset 降低的是每帧展开、排序和绘制的 scratch 成本，并不等同于 out-of-core source residency。

后续 `GaussianRenderDomain` 将把页面变成真正可独立驻留的持久资源，并建立在 `PersistentRenderWorld` 之上；RDG 继续只表达当前帧的依赖、pass 和 transient workset。

## 2. 当前切片：静态 SOG v2

静态 SOG v2 路径提供严格、可测试的 PlayCanvas / SuperSplat 兼容入口：

- 支持打包 `.sog` 和未打包 `meta.json` + WebP/PNG streams；
- 校验版本、数量、尺寸、文件引用、codebook 和 SH 索引；
- 解码 means，并保留 rotation、scale、opacity 与 SH 的紧凑 SOG 表示；
- 直接创建分页 `SogV2Native` 资产，由 GPU preprocess 完成 covariance 与外观展开；
- 使用官方工具生成的 fixture 做回归验证，并同时覆盖 native 与 WASM 构建。

旧的 native 100 万 / WASM 50 万 splat 兼容上限已经移除；SOG v2 格式本身也没有这个上限。静态加载器仍保留 archive 大小、单流/总流大小、图像尺寸和解码图像总字节数等安全资源预算，因此“没有格式特有的点数上限”不代表接受无限输入。

这一阶段证明的是**格式语义、紧凑资产入口和编码感知渲染兼容**，不是完整的 out-of-core runtime。首切只接受自包含 `.sog`，或由安全相对路径组成的未打包 streams；不跟随 bundle 缺失项指向的外部 URL，也不允许 metadata 注入绝对 URL。数据图必须是保留原始 8-bit 通道的 lossless WebP 或 PNG。

## 3. Streamed SOG 是独立生命周期

官方 Streamed SOG 需要保留流式语义，不能降级成“递归下载全部文件后创建一个静态 `GaussianAsset`”。后续实现至少包括：

- 读取并验证 `lod-meta.json`、层级树及节点文件/范围映射；
- 按视锥、投影误差和预算决定节点请求；
- 支持 HTTP range 或子资源请求、取消、重试和去重；
- 管理 CPU 解码缓存、GPU 页面驻留、逐帧上传预算与父节点回退；
- 让叶节点直接进入 encoding-aware preprocess，而不创建整场景展开副本。

静态 SOG 与 Streamed SOG 会共享量化、codebook、SH 和页面编码逻辑，但拥有不同的资产身份与生命周期。

## 4. 依赖关系与并行化

- **GPU-driven / Render World：** 静态分页格式和 encoding-aware preprocess 已可独立推进；真正的页面驻留、eviction 与 GPU-driven 提交应建立在稳定的 `PersistentRenderWorld` 基线之上。
- **Rayon：** 不是格式迁移的前置条件。先用 conformance 测试锁定语义，再对已测量的字节解析、图像解码和量化转换热点并行化。covariance 等紧凑数据展开已移到 GPU；native 可对剩余 CPU 热点使用 Rayon，WASM 则需要单独评估 worker、线程与 SIMD 路径。
- **通用神经渲染抽象：** 暂不发布。等第二种表示真正接入后，再从资源驻留、相机依赖准备、时域状态和合成需求中提炼交集。

## 5. 实施顺序

1. **静态资产迁移（当前里程碑）：** PLY、NPZ、SPZ、SOG 直接生成分页 `GaussianAsset`，渲染器按 encoding GPU 解码，并建立统一的实例 workset。
2. **静态驻留闭环：** 测量各格式 CPU/GPU source bytes、峰值加载内存和 workset 成本，补齐页面上传预算、可见性以及 eviction。
3. **Streamed SOG：** 加入 manifest/tree/range 资产、节点选择、缓存、LOD 回退和预算化上传。
4. **性能闭环：** 以基准数据决定 CPU 并行、GPU 解码/排序、压缩驻留和移动端降级策略。
5. **第二种表示：** 用真实实现检验共享边界，再决定 Myth 的神经渲染基础设施和公共 API。

## 相关文档

- 使用静态 Gaussian 资产 → [3DGS 融合渲染](/zh/advanced/3dgs-integration)
- 了解持久场景与帧合成 → [渲染路径与帧合成](/zh/architecture/rendering-pipeline)
- 了解逐帧资源依赖 → [Render Graph 渲染图](/zh/architecture/render-graph)
