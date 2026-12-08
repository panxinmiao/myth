# 从 Myth 0.3 升级到 0.4

使用 Rust 1.92 或更新版本。两版都采用 wgpu 29。让应用依赖一份固定版本的 0.4.0 源码，并使用同一份源码里的示例。打开已有场景前，先备份整个项目，包含引用的源资产和导入所需文件。[快速开始](/zh/guide/quick-start) 给出了本地依赖配置。

## 配置 Cargo feature

默认仍启用 `winit`、`gltf`、`http` 和 `advanced_noise`。关闭默认 feature 后，
请显式声明应用所需的能力。

| 需求 | 0.4 配置 |
| --- | --- |
| 场景文档和项目资产工作流 | 启用 `scene-io`。需要读取带地形组件的场景时同时启用 `terrain`。 |
| Gaussian NPZ / SPZ | 将 `gaussian-npz` / `gaussian-spz` 改为 `3dgs-npz` / `3dgs-spz`。可用 `3dgs-full` 启用全部支持的格式和 voxel 碰撞。 |
| 渲染图检查 | 启用 `rdg_inspector`。`debug_view` 单独启用渲染调试视图。 |
| 并行场景更新 | `parallel_animation` 和 `parallel_transforms` 提供相应的原生并行模式。分别显式配置运行模式。 |

帧调度默认同步。GPU-driven 网格提交默认是 `GpuDrivenMode::Off`。
原生 render worker 和驱动管线缓存需要显式启用。可按目标平台和应用负载比较开启前后的表现。

## 迁移场景和渲染代码

| 0.3 用法 | 0.4 迁移 |
| --- | --- |
| `scene.node(&handle).set_position(...)` | 通过 `scene.edit_node(handle).set_position(...)` 写入，通过 `scene.node(handle)` 读取。 |
| `query_main_camera_bundle`、`query_camera_bundle`、`query_light_bundle` 或 `get_light_bundle` | 用 `main_camera_bundle`、`camera_bundle` 或 `light_bundle` 读取，用 `edit_main_camera_bundle`、`edit_camera_bundle` 或 `edit_light_bundle` 修改。 |
| `query_mesh_bundle` | 用 `mesh(handle)` 读取网格，用 `edit_node_transform(handle, edit)` 修改变换。 |
| `get_global_transform(handle)` | `world_transform(handle)` 返回 `Option<Affine3A>`，应用需要显式处理节点缺失。 |
| 直接读写自定义材质字段或自行实现 `RenderableMaterialTrait` | 使用生成的 `uniforms()`、`uniforms_mut()`、`settings()` 和纹理访问器。手写材质通过 `publication_gate()` 返回每个实例的 `MaterialPublicationGate`，修改渲染相关数据时持有写锁。完整构造 `MaterialSettings` 时需填写 `blend_state`。 |
| `GaussianCloudHandle`、`AssetServer::gaussian_clouds` 或 `add_gaussian_cloud` | 改用 `GaussianAssetHandle`、`AssetServer::gaussian_assets` 和 `add_gaussian_asset`。直接构造 `GaussianCloud` 时，将 `color_space` 设为 `GaussianColorSpace::SrgbRec709Display` 或 `LinRec709Display`，再调用 `try_pack_myth_packed_v1()` 转换。 |
| 手动构建或消费提取的绘制行 | 将 `ExtractedScene` 的调用适配到 `RenderRows`，用 `previous_world_matrix(index)` 取上一姿态。每个有时序历史的输出复用自己的 `ViewId`。 |
| `Prefab::animations` 持有动画 clip | 类型和修改入口需适配共享的 `Arc<AnimationClip>`。动作绑定到实例化后的场景节点。 |
| 直接获取、上传或提交自定义 RenderGraph 资源 | 使用逻辑资源 ID，通过 `PrepareContext::queue_writes` 上传资源。由 Composer 编译并发布渲染器托管的图。自定义透明阶段需要传递颜色和当前深度。 |
| egui pass 输入和输出 | 对 `UiPass::begin_frame` 返回的输入调用 `UiFrameInput::run`，将得到的 `UiFrameOutput` 传给 `UiPass::end_frame`。 |
| 自定义 winit 事件桥接 | 调用 `process_window_event` 时传入坐标缩放，单独处理 resize，经 `process_device_event` 转发锁定光标的相对位移。 |

先用 `Engine::render_active_scene` 跑通基础帧，再恢复自定义 pass 或额外视图。用
应用实际的输出配置复查窗口缩放、相机切换、取消和各自的时序历史。
[场景与节点](/zh/guide/scene-graph) · [RenderGraph](/zh/architecture/render-graph) · [多视图渲染](/zh/guide/render-views) · [材质管线覆写](/zh/advanced/material-pipeline-overrides)

## 迁移项目和资产

1. Scene IO 读写首个公开支持的场景格式 v12。移动场景时，携带资源目录和引用的源文件，再打开副本确认资源能够加载。
2. 使用地形时，保留编辑源和烘焙数据集，并在重新打开场景时确认地形能够加载。
3. 从源文件重新生成早期实验性 MGS 资产，使用 `0.13` 格式。绑定 Packed MCS `0.1` 碰撞数据需要 Gaussian Package `0.17`。读取器也接受 Package `0.15` 和该版本原有的 PlayCanvas 碰撞配置。在替换部署中的资产之前，确认新版资产能完成解码和渲染。这些格式仍处于预发布阶段。

[场景持久化](/zh/guide/scene-io) · [地形系统](/zh/architecture/terrain-system) · [Gaussian 迁移](/zh/advanced/3dgs-integration)

## 更新 Python 项目

使用 Python 3.10 或更新版本。在干净的虚拟环境中，从对应的 0.4.0 源码或匹配的 wheel 安装绑定。

- 将 `GaussianCloud` 改为 `GaussianAsset`，使用 `scene.add_gaussian_asset(name, asset)` 将资产加入场景。Gaussian 资产的 `color_space` 将 `"srgb"`、`"linear"` 分别改为 `"srgb_rec709_display"`、`"lin_rec709_display"`。纹理加载继续使用自身的色彩空间取值。
- 切换活动场景时，已有的场景和节点句柄仍属于原场景。用 `set_active_scene(scene)` 切换场景。调用 `remove_scene(scene)` 后，该场景及其节点的句柄会失效。`App` 回调抛出的异常可在 `App.run()` 外捕获。
- 用 `Renderer.load_scene()` 加载 v12 `.mythscene` 并离屏渲染。移动场景时，携带场景资产目录和引用文件。
- `render_and_record()` 录制本次调用提交的输出。检查活动相机，以及输出尺寸和格式是否与会话匹配。若调用抛出 `RuntimeError`，模拟可能已推进，录制会话不会为这次失败分配帧索引。

[Python 安装、嵌入与录制](/zh/guide/python)
