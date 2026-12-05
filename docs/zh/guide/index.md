---
description: 查找 Myth Engine 的 Rust 与 Python 入门、场景和渲染指南，以及高斯溅射和地形集成文档。
---

# Myth Engine 文档

[Myth 0.4 新特性](./whats-new-0.4.md)

## 开始项目

- [快速开始](./quick-start.md)带你用 Rust 编写一个渲染纹理立方体的应用。
- [Python 绑定](./python.md)介绍安装、创建场景和离屏渲染。
- [从 0.3 升级到 0.4](./upgrade-0.4.md)说明 Cargo feature、API 和既有资源的迁移方法。
- [特性总览](./features.md)帮助你按项目需要选择能力和 Cargo feature。

## 构建场景与渲染

- [场景与节点](./scene-graph.md)介绍节点、变换、相机和灯光。
- [资产、glTF 与动画](./assets-animation.md)说明资源导入和动画播放。
- [场景保存与资源管理](./scene-io.md)说明保存、重开、资源引用和打包。
- [渲染路径与帧合成](../architecture/rendering-pipeline.md)介绍渲染设置、输出和自定义 pass。
- [多视图渲染](./render-views.md)说明如何在一次更新后用多台相机渲染同一场景。
- [无头与离屏渲染](../advanced/headless-rendering.md)说明如何渲染到纹理并读取结果。

## 集成大规模三维资产

- [Gaussian 集成](../advanced/3dgs-integration.md)介绍支持的格式，以及如何在同一场景中使用高斯溅射和普通网格。大型资产见[加载与流式传输](../advanced/3dgs-streaming.md)。
- [地形运行与原点迁移](./terrain-runtime.md)介绍地块流式加载、表面查询和大世界坐标。[地形离线工具](./terrain-tools.md)说明如何准备和烘焙地形。

[WebGPU 在线演示](/gallery/) · [运行示例](./examples.md)
