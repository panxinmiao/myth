# 引擎简介

Myth Engine 是用 Rust 编写、基于 wgpu 的实时 3D 渲染引擎。你可以用它构建原生交互场景和 WebGPU 应用，也可以通过 Python 绑定自动执行离屏渲染。

场景 API 管理相机、灯光、网格、材质和动画。应用可以在同一场景中渲染高斯溅射与网格，流式加载烘焙后的地形，并保存可重新编辑的场景及其资源引用。

## 选择集成方式

- 需要输入、窗口和单个相机时，使用应用默认帧循环，见 [Rust 快速开始](./quick-start.md)。
- 生成图片、视频帧或向其他应用嵌入视图时，使用[离屏渲染](../advanced/headless-rendering.md)。
- 按所需的效果选择[渲染路径](../architecture/rendering-pipeline.md)，并通过[自定义材质与渲染 pass](../advanced/custom-shader.md)扩展它。
- 需要用脚本配置场景和执行渲染时，使用 [Python 绑定](./python.md)。

各专题入口见[文档总览](./index.md)，可用的 Cargo feature 见[特性总览](./features.md)。
