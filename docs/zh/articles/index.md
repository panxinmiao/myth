# 文章

关于 Myth Engine 的设计、架构或实现细节等内容的文章。

## 文章列表

### [Myth Engine 0.4.0 候选版｜流式 3DGS、GPU 驱动渲染与大世界地形](/zh/articles/myth-0-4)

从 0.3.0 出发，了解高斯与地形如何流送、网格如何交给 GPU 提交，以及新编辑器与多视图管线带来的变化。文中附有 SSGI 优化前后的实测数据。

---

### [构建基于 SSA 的声明式渲染图](/zh/articles/render-graph-design)

通过叠加层和可选模糊了解 Myth 渲染图中的 SSA 句柄、死 Pass 剔除和临时纹理生命周期。

接口和编译流程参见[渲染图参考](/zh/architecture/render-graph)。
