# 核心特性总览

Myth 0.4 是一个 Rust 渲染引擎，可用于交互式场景和无窗口渲染。默认构建启用 `winit`、`gltf`、`http` 和 `advanced_noise`。场景文档、流式地形和高斯渲染分别通过独立的 Cargo 特性启用。

## 能力矩阵

| 领域 | 能力 |
| :--- | :--- |
| **核心架构** | 基于 SSA 的 RenderGraph 会剔除无用通道并复用兼容的临时资源。多个相机可共享提取后的场景数据，每个视图独立保存历史帧。 |
| **平台与后端** | Windows、macOS 和 Linux 桌面端通过 wgpu 使用 Vulkan、Metal 或 DX12。支持 WebGPU 的浏览器可运行 WebAssembly 版本。脚本也可通过 [Python 绑定](./python)调用引擎。 |
| **光照** | 支持聚类前向光照、基于图像的光照、矩形面光源和方向光级联阴影。支持 PCSS 的光源可呈现接触处清晰、远处渐软的阴影。[软阴影](../advanced/soft-shadows) |
| **材质** | 金属度与粗糙度 PBR 材质支持清漆、虹彩、透射、绒光和各向异性，也可使用 Phong、无光照材质和自定义材质。 |
| **屏幕空间特效** | SSAO、SSR、SSGI、SSSS（次表面散射） |
| **后处理** | HDR 管线、Bloom、色彩分级、TAA / FXAA / MSAA、CAS 锐化 |
| **环境** | 程序化天空（Hillaire 2020 大气散射）、日月星辰、昼夜循环、Skybox、HDR 环境贴图 |
| **3D 高斯溅射** | 实验性的 `3dgs` 渲染器可在同一视图中绘制网格和高斯点，并按高斯实例开启光照和阴影。基础特性支持加载 PLY 和流式加载 MGS。`3dgs-full` 还支持 NPZ、SPZ、静态和流式 SOG，以及驻留式体素碰撞。[高斯渲染集成](../advanced/3dgs-integration) |
| **地形** | 原生地形预览功能（`terrain`）按相机位置加载烘焙后的地形页，并提供地表和碰撞查询。[运行杉林河谷](./examples#cedar-crossing) · [地形系统](../architecture/terrain-system) |
| **资产与场景** | glTF 2.0 资源可异步加载，支持 PBR 材质、动画和变形目标。启用 `gltf-meshopt` 可加载 meshopt 压缩资产，启用 `scene-io` 可读写 `.mythscene` 文档。[场景读写](./scene-io) |
| **工具** | 原生编辑器预览版可导入模型、编辑材质并为相机设置关键帧。启用 `egui` 可集成界面，启用 `rdg_inspector` 可检查渲染图，启用 `debug_view` 可使用渲染调试视图。[编辑器快速开始](/zh/editor/quick-start) |
| **帧捕获** | 窗口和无窗口应用都可捕获已提交的最终 LDR 帧。无窗口应用还支持同步读取像素，以及用于连续导出的非阻塞回读流。[无窗口渲染](../advanced/headless-rendering) |

## 设计取舍

- Myth 提供场景、动画和渲染系统，物理、音频和网络库由应用选择。
- 渲染器可在无窗口模式下运行，也可接入已有事件循环。帧调度默认同步执行。GPU 驱动的网格提交属于实验功能，默认关闭。在支持的设备上，`GpuDrivenMode::Auto` 对符合条件的绘制组使用 GPU 裁剪与间接绘制，其余绘制组由 CPU 直接提交。[0.4 新增功能](./whats-new-0.4)
- 渲染通道声明要读写的资源，渲染图据此推导执行顺序和资源生命周期，由 wgpu 完成后端状态转换。[RenderGraph 渲染图](../architecture/render-graph)

## 渲染路径一览

可通过 `RendererSettings` 选择渲染路径。

- **`RenderPath::HighFidelity`（高保真）** 是默认路径。它采用 HDR 管线，支持色调映射、泛光、屏幕空间效果、TAA、FXAA 和可选的高斯渲染。场景和视图设置决定哪些通道实际运行。
- **`RenderPath::BasicForward`（基础前向）** 直接绘制 LDR 场景，支持 PBR 材质、光照、阴影和硬件 MSAA，适合只需前向着色的场景。

详见 [渲染路径与帧合成](/zh/architecture/rendering-pipeline)。

## 下一步

- 从[快速开始](./quick-start)和[场景与节点指南](./scene-graph)搭建第一个场景。
- 运行 [0.4 示例](./examples)，或查阅[从 0.3 升级的步骤](./upgrade-0.4)。
