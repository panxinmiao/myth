# 文章

关于 Myth Engine 的设计、架构或实现细节等内容的文章。

## 文章列表

### [MGS 与 Myth 3DGS 工具链](https://panxinmiao.github.io/myth-gaussian-toolchain/zh/articles/myth-gaussian-toolchain)

为什么所有 MGS 都可流式寻址，为什么空间分块是基础而多 LOD 存储是可选项，以及 container、codec、authoring 与 runtime 契约为何必须相互独立。本文还说明 SOG 与 Streamed SOG 互操作、可复现构建和字节范围部署。

---

### [构建基于 SSA 的声明式渲染图](/zh/articles/render-graph-design)

通过叠加层和可选模糊了解 Myth 渲染图中的 SSA 句柄、死 Pass 剔除和临时纹理生命周期。

接口和编译流程参见[渲染图参考](/zh/architecture/render-graph)。
