# Gaussian Runtime 架构与路线

Myth 的近期目标是先做出高质量、可测量、可流式扩展的 Gaussian runtime，再由第二种神经表示检验并提炼通用抽象。当前不会为了覆盖未知表示而提前发布笼统的 `Neural*` 公共 API。

## 1. 架构边界

格式兼容、内存模型和 GPU 运行时是三个不同的变化轴，必须分层演进：

```mermaid
flowchart TB
    A["静态格式适配器<br/>NPZ · SPZ · SOG v2"] --> B["GaussianCloud<br/>当前兼容适配器"]
    B --> C["GaussianRenderDomain<br/>计划中的专用运行时"]
    D["Streamed SOG 资产<br/>manifest · tree · range fetch"] --> C
    C --> E["PersistentRenderWorld<br/>持久 GPU 实体与资源"]
    C --> F["RDG<br/>逐帧依赖、pass 与 transient 资源"]
```

### Source-format 层

格式适配器负责字节获取、版本和边界验证、解量化与语义转换。NPZ、SPZ、静态 SOG 和未来的 Streamed SOG 可以共享数学实现，但不应把各自的文件布局泄漏到渲染 API。

SOG 兼容以官方 PlayCanvas / SuperSplat 产物和 conformance fixture 为准；Myth 的内部 GPU 布局可以不同，不需要复制 JavaScript 对象模型。

### `GaussianCloud` 兼容层

`GaussianCloud` 是当前静态加载器与既有渲染路径之间的兼容适配器。它适合完整驻留的小型或中型点云，却不应成为未来流式运行时的永久 ABI：把所有节点展开到一个 CPU 向量会丢失 LOD、分块、来源范围和驻留信息，并放大峰值内存。

当前 SOG 兼容入口因此采用保守的完整驻留预算：native 最多 100 万 splats，WASM 最多 50 万。这个限制来自 `GaussianCloud` 固定 128 B/splat 的展开布局和当前单 storage-buffer 上传方式，不是 SOG v2 格式本身的上限。该兼容层还会拒绝无法写入现有 f16 covariance ABI 的极端 scale；分页、压缩驻留与更宽动态范围应由后续 runtime 解决。

### `GaussianRenderDomain` 运行时层

计划中的 `GaussianRenderDomain` 负责 Gaussian 特有的持久状态：GPU 页面、节点驻留、可见性与 LOD、排序、上传预算、材质/SH 变体以及 draw preparation。它构建在 `PersistentRenderWorld` 之上，以稳定实体身份跨帧保存资源；RDG 只表达当前帧的依赖、pass 和 transient 资源。

这个边界让 Gaussian 可以复用 GPU-driven 和 Render World 的基础设施，又不会把 Gaussian 的排序与流式策略塞进通用场景类型。

## 2. 首个切片：静态 SOG v2

第一阶段用严格、可测试的 SOG v2 导入打通 PlayCanvas / SuperSplat 兼容链路：

- 支持打包 `.sog` 和未打包 `meta.json` + WebP streams；
- 校验版本、数量、尺寸、文件引用、codebook 和 SH 索引；
- 解码 means、rotation、scale、opacity、SH 与 antialias 语义；
- 通过当前 `GaussianCloud` 接入既有场景与渲染路径；
- 使用官方工具生成的 fixture 做回归验证，并同时覆盖 native 与 WASM 构建。

这一阶段证明的是**格式语义与资产入口兼容**，不是完整的 out-of-core runtime。

首切只接受自包含 `.sog`，或由安全相对路径组成的未打包 streams；不跟随 bundle 缺失项指向的外部 URL，也不允许 metadata 注入绝对 URL。数据图必须是保留原始 8-bit 通道的 lossless WebP 或 PNG。

## 3. Streamed SOG 是独立资产类型

官方 Streamed SOG 需要保留流式语义，不能降级成“递归下载全部文件后创建 `GaussianCloud`”。后续实现至少包括：

- 读取并验证 `lod-meta.json`、层级树及节点文件/范围映射；
- 按视锥、投影误差和预算决定节点请求；
- 支持 HTTP range 或子资源请求、取消、重试和去重；
- 管理 CPU 解码缓存、GPU 页面驻留、逐帧上传预算与父节点回退；
- 让叶节点直接解码/上传到 `GaussianRenderDomain`，不展开整场景副本。

静态 SOG 与 Streamed SOG 会共享量化、codebook、SH 和协方差构建逻辑，但拥有不同的资产身份与生命周期。

## 4. 依赖关系与并行化

- **GPU-driven / Render World：** 静态格式加载可以与其并行推进；`GaussianRenderDomain` 的持久驻留和 GPU-driven 提交则应建立在稳定的 `PersistentRenderWorld` 基线之上。
- **Rayon：** 不是启动 SOG 兼容工作的前置条件。先用 conformance 测试锁定语义，再对已测量的解码、解量化、协方差构建和排序热点并行化。native 可使用 Rayon；WASM 需要单独评估 worker、线程与 SIMD 路径，不能默认主线程并行能力等价。
- **通用神经渲染抽象：** 暂不发布。等第二种表示真正接入后，再从资源驻留、相机依赖准备、时域状态和合成需求中提炼交集。

## 5. 实施顺序

1. **SOG v2 conformance：** 完成静态打包/未打包导入、错误边界和 native/WASM 验证。
2. **静态 `GaussianRenderDomain`：** 将现有完整驻留云迁入持久 GPU 状态，建立上传、可见性、排序和提交接口。
3. **Streamed SOG：** 加入 manifest/tree/range 资产、节点选择、缓存和预算化上传。
4. **性能闭环：** 以基准数据决定 CPU 并行、GPU 解码/排序、压缩驻留和移动端降级策略。
5. **第二种表示：** 用真实实现检验共享边界，再决定 Myth 的神经渲染基础设施和公共 API。

## 相关文档

- 使用静态 Gaussian 资产 → [3DGS 融合渲染](/zh/advanced/3dgs-integration)
- 了解持久场景与帧合成 → [渲染路径与帧合成](/zh/architecture/rendering-pipeline)
- 了解逐帧资源依赖 → [Render Graph 渲染图](/zh/architecture/render-graph)
