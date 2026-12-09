---
title: Myth 0.4 新特性
description: Myth 0.4 带来三阶段帧管线、按需准备的 RenderGraph、GPU 驱动网格提交、流式高斯与地形，以及原生场景编辑器预览。
---

# Myth 0.4 新特性

Myth 0.4.0 重构了从场景更新到帧提交的过程。渲染器可以跨帧、跨视图复用数据，应用也可以按需加载大型高斯场景和地形。这一版还新增了场景制作与保存工作流，并扩展了光照、材质和动画接口。

## 三阶段帧管线与多视图渲染 {#frame-pipeline}

场景更新、提取与视图渲染拆为三个阶段。场景更新后发布 `SceneFrame`，渲染器再提取出可供多个视图共享的 `RenderWorldFrame`。游戏主相机、离屏监看窗口和录制视图可以读取同一批网格、材质和动画姿态。各视图分别选择相机与输出尺寸，独立裁剪和排序，并通过稳定的 `ViewId` 保留各自的时序历史。

场景会记录变换、拓扑和渲染组件的变更，输入未变时，渲染器可以复用已提取的数据。

[同一个场景，多个视图](../articles/multi-view-rendering) · [多视图渲染指南](./render-views)

### 并行场景更新与原生帧调度 {#native-frame-scheduling}

原生 Rust 应用可以分别启用 `parallel_animation` 和 `parallel_transforms` Cargo feature，再按场景开启对应模式。工作量足够时，Myth 可以并行采样多个动画混合器，并按原顺序应用采样后的姿势。互不重叠的子树也可以并行更新世界变换。小规模或稀疏的变换更新沿用串行路径。

在流水线模式下，`NativeFramePipeline` 让工作线程更新下一帧的世界，调用线程同时渲染已提取的当前帧视图，并负责窗口呈现。应用也可以通过 `NativeRenderWorker` 把持有渲染数据的视图快照交给独立的渲染线程。`App` 和 `Renderer` 默认采用同步调度。

[世界更新、提取与渲染](../architecture/three-stage-frame)

## 按需准备的 RenderGraph {#render-graph}

RenderGraph 在剔除无用 Pass 后，再为保留下来的 Pass 准备 GPU 管线、资源绑定和场景数据。关闭某项效果时，也能省去与它相关的 CPU 准备工作。兼容的材质可以共享 uniform 缓冲区，兼容的静态网格可以共用 GPU 几何页。

渲染器在帧提交到队列后才发布持久资源并推进时序历史。若本帧放弃提交，下一次渲染仍可使用上一帧已提交的历史。

[RenderGraph 架构](../architecture/render-graph) · [材质系统](../architecture/material-system)

## GPU 驱动的网格提交 {#gpu-driven-meshes}

符合条件的网格实例可以常驻 GPU，由计算着色器裁剪，并通过间接绘制提交。实验性的 `GpuDrivenMode::Auto` 会分别为主渲染、深度预通道和阴影的各类绘制选择 GPU 提交或 CPU 直接提交。`Required` 会明确报告不受支持的绘制类。默认模式为 `Off`。

## 分页高斯资产、流式加载与光照 {#gaussian-splatting}

- **分页资产与流式加载。** `GaussianAsset` 将高斯点存为紧凑数据页。常驻的 PLY、NPZ、SPZ 和 SOG v2 与流式资产共用渲染运行时。MGS 和 Streamed SOG 可以按需读页，打包的 MGS 支持通过 HTTP 获取并校验独立字节范围。各视图独立选择细节层级，直到替换数据就绪才切换。
- **光照与阴影。** 网格和高斯实例可以相互投影。高斯受光与投影可按实例开启，默认使用资产保存的辐射颜色。SPZ v4 的四阶球谐资产现在可保留并渲染全部 25 个系数。
- **场景包与碰撞。** Gaussian Package 可以保存视点、导览和标记，并将 MGS 视觉资产与 MCS 碰撞流绑定。应用可在相机加载可见数据的同时，独立为角色请求附近的碰撞覆盖。

启用 `3dgs` 可使用实验性的高斯运行时，启用 `3dgs-full` 可获得完整的来源格式与体素碰撞支持。MGS `0.13`、Gaussian Package `0.17` 和 MCS `0.1` 仍为预发布格式。

[高斯渲染集成](../advanced/3dgs-integration) · [加载与流式传输](../advanced/3dgs-streaming) · [Myth Collision Stream](../architecture/myth-collision-stream)

## 流式地形与大世界坐标 {#terrain}

原生 `terrain` 预览可将源高度场烘焙成分页数据集。运行时根据相机选择地形细节，玩法逻辑可以围绕角色请求地表和碰撞数据，并通过原点迁移保持大范围移动时的局部坐标精度。地形工作流支持 PBR 分层材质，以及按区域管理植被、道路和水面。

[地形系统](../architecture/terrain-system) · [地形离线工具](./terrain-tools)

## 原生编辑器与版本化场景文件 {#editor-and-scene-io}

原生编辑器预览支持多场景工程、资产导入与重导入、材质与场景编辑、恢复，以及角色动画和相机共用的时间线。可以离屏检查指定帧，也可以使用 FFmpeg 和 ffprobe 导出镜头视频。

版本化的 `.mythscene` 记录场景及其源资产引用。Rust 应用可通过 `scene-io` 直接加载、保存和验证场景文档。Myth 0.4 首次公开支持的场景格式为 v12。

[场景保存与资源管理](./scene-io) · [场景持久化架构](../architecture/scene-persistence)

## 光照、材质与画质改进 {#lighting-and-image-quality}

- **矩形面光源**通过 LTC 着色模拟具有尺寸和朝向的窗户、柔光箱等光源。支持的灯光可使用 PCSS，使阴影在接触处较清晰，随遮挡物和受影面的距离增加而变软。默认仍为 PCF。
- **材质管线控制**新增显式混合状态，以及深度、阴影和透明绘制顺序的覆写选项。
- **屏幕空间效果**也有改进。SSR 使用材质着色法线，并修正转镜时平面反射的历史重投影。SSGI 减少了重复的颜色采样和持久纹理占用。TAA 改善了静止镜头下细小自发光细节的稳定性。

[矩形面光源](../advanced/area-lights) · [软阴影](../advanced/soft-shadows) · [材质管线覆写](../advanced/material-pipeline-overrides)

## 动画、交互与帧捕获接口 {#runtime-apis}

动画动作新增跨帧事件、播放相位和循环次数控制。相机可连续更新姿态、视场角与正交尺寸，同时延续时序历史，应用也可以显式声明镜头切换。

`Camera::screen_ray` 和 `Scene::raycast` 支持 CPU 侧静态三角网格拾取。高斯场景另有基于已提交视图的异步视觉拾取接口。有窗口和离屏应用均可按需回读一帧最终 LDR 图像。

[资产与动画](./assets-animation) · [高斯导航与拾取](../advanced/3dgs-viewer-navigation) · [离屏渲染与帧捕获](../advanced/headless-rendering)

## Python 绑定与 WebGPU 兼容 {#python-and-webgpu}

Python 可以只读加载保存的 `.mythscene` 文件并离屏渲染。应用可以主动切换和移除场景，也可以添加和移除节点。回调中的异常由 `App.run()` 向调用方抛出。glTF 加载支持 meshopt 压缩，`App` 和 `Renderer` 均可加载常驻高斯资产。Python 也新增了矩形面光源和阴影滤波控制。

`render_and_record()` 录制本次调用提交的画面。WebGPU 构建为受影响的 WebKit 浏览器提供兼容上传路径。

[Python 绑定](./python)

## 开始使用 0.4 {#getting-started}

[Rust 快速开始](./quick-start) · [从 0.3 升级](./upgrade-0.4) · [运行示例](./examples)
