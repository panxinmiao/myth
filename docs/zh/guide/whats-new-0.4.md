---
title: Myth 0.4 新特性
description: 在 Myth 0.4 候选版中体验高斯与网格的光影、流式地形、可编辑场景和多相机渲染。
---

# Myth 0.4 新特性

本页介绍 Myth 0.4.0 的候选版 `0.4.0-rc.1`。可以用候选版源码运行下方示例。已有 0.3 工程可先查看 [升级指南](./upgrade-0.4)。实现细节与 SSGI 实测数据见 [候选版发布说明](../articles/myth-0-4)。

## 让网格树干与高斯树冠共享光影

打开 Memory Grove 并展开 **Roots & leaves**，对比网格树干和高斯树冠投下的阴影。在自己的应用中启用实验性的 `3dgs` 特性后，可以按实例开启受光和投影。MGS 或 Streamed SOG 可逐步加载视觉细节。Gaussian Package 还可为 MGS 视觉资产绑定独立流送的 MCS 碰撞数据。

[在示例库打开 Memory Grove](/gallery/?example=memory_grove) · [在本地运行](./examples#memory-grove) · [高斯数据流式加载](../advanced/3dgs-streaming)

## 穿过按需加载的杉林河谷

杉林河谷使用 512 × 512 米的地形数据集。按 **Tab** 从飞行模式切换到第三人称角色，角色会请求脚下的碰撞页。原生地形预览通过 `terrain` 特性启用，使用离线烘焙的数据集。

[运行杉林河谷](./examples#cedar-crossing) · [地形架构](../architecture/terrain-system)

## 把编辑器里的场景带入 Rust 应用

使用 Rust 1.92 或更新版本，在候选版源码根目录启动原生编辑器预览版。

```sh
cargo run --locked --release -p myth_editor
```

导入模型、修改材质并保存为 `.mythscene`。在 Rust 应用中启用 `scene-io` 后，即可加载文档及其引用的素材。[保存和加载场景](./scene-io)

## 用多台相机观察同一帧

游戏主相机和离屏视图可以共用一份渲染世界，读取同一批网格、材质和动画姿态。为每个输出复用稳定的 `ViewId`，即可分别保留时序历史。默认采用同步调度。

[世界更新、提取与渲染](../architecture/three-stage-frame) · [RenderGraph](../architecture/render-graph)

## 调整网格提交方式与光影

- **GPU 驱动的网格提交**属于实验功能，默认关闭。运行 `cargo run --locked --release --example gpu_driven_lab`，按 **F1** 选 `Off`、按 **F2** 选 `Auto`。Myth 会分别为主渲染、预通道和阴影中的各组绘制选择路径。[RenderGraph](../architecture/render-graph)
- **矩形面光源**可以模拟窗户和柔光箱，光源的宽、高与朝向会改变高光形状。可以运行光阑习作观察效果。为支持的光源开启 PCSS 后，物体与地面接触处的阴影更清晰，离开接触处后边缘逐渐柔化。[光阑习作](./examples#aperture-study) · [矩形面光源](../advanced/area-lights) · [软阴影](../advanced/soft-shadows)

## 新建项目或从 0.3 升级

[快速开始](./quick-start) · [从 0.3 升级](./upgrade-0.4)
