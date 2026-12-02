# 从 Myth 0.3 升级到 0.4

使用 Rust 1.92 或更新版本。两版都采用 wgpu 29 API。试用候选版时固定一份
0.4 源码，并使用同一提交里的示例。[快速开始](/zh/guide/quick-start) 给出了本地依赖配置。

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
| `get_*_bundle` 和可变 bundle 查询 | 选择对应的读取 bundle 或 `edit_*_bundle` 回调。使用具体属性的编辑入口保留细粒度变更跟踪。 |
| `get_global_transform(handle)` | `world_transform(handle)` 返回 `Option<Affine3A>`，应用需要显式处理节点缺失。 |
| 直接读写自定义材质字段或自行实现 `RenderableMaterialTrait` | 使用生成的 `uniforms()`、`uniforms_mut()`、`settings()` 和纹理访问器。手写材质提供每实例的发布锁。完整构造 `MaterialSettings` 时需处理 `blend_state`。 |
| 手动构建或消费提取的绘制行 | 将 `ExtractedScene` 的调用适配到 `RenderRows`，用 `previous_world_matrix(index)` 取上一姿态。每个有时序历史的输出复用自己的 `ViewId`。 |
| `Prefab::animations` 持有动画 clip | 类型和修改入口需适配共享的 `Arc<AnimationClip>`。动作绑定到实例化后的场景节点。 |
| 直接获取、上传或提交自定义 RenderGraph 资源 | 使用逻辑资源 ID 与 prepare context 的上传或绑定入口，由 Composer 编译并发布渲染器托管的图。自定义透明阶段需要传递颜色和当前深度。 |
| egui pass 输入和输出 | 通过 `begin_frame` 返回的 `UiFrameInput` 运行 UI，将 `UiFrameOutput` 传给 `end_frame`。 |
| 自定义 winit 事件桥接 | 调用 `process_window_event` 时传入坐标缩放，单独处理 resize，经 `process_device_event` 转发锁定光标的相对位移。 |

先用 `Engine::render_active_scene` 跑通基础帧，再恢复自定义 pass 或额外视图。用
应用实际的输出配置复查窗口缩放、相机切换、取消和各自的时序历史。
[场景与节点](/zh/guide/scene-graph) · [RenderGraph](/zh/architecture/render-graph) · [多视图](/render-views) · [材质管线覆写](/zh/advanced/material-pipeline-overrides)

## 迁移项目和资产

1. 复制整个工程，包括相对路径引用的源资产和导入输入。先用 0.4 打开副本，
   保存并重开，核对引用后再切换工作目录。Scene IO 写出 v12。旧编辑器可能无法打开
   新版保存的文档。
2. 使用地形预览时，将地形编辑源和烘焙产物分别保留。场景迁移后复验烘焙产物，
   重开时运行时会重新加载驻留页。
3. 将 `GaussianCloudHandle` 和 `add_gaussian_cloud` 改为
   `GaussianAssetHandle` 和 `add_gaussian_asset`。将早期实验性 MGS 资产替换为
   0.13 版。绑定 Packed MCS 0.1 碰撞数据需要 Gaussian Package 0.17。
   读取器也兼容已有的 Package 0.15 及其原有的 PlayCanvas 碰撞配置。
   替换已部署资产前做完整解码验证。这些格式仍处于预发布阶段。
4. 在干净 Python 环境中安装实际发行的 wheel 验证。更新用到的驻留式 Gaussian
   类名和外观编码。录制只接收当前提交帧，目标不兼容或本次无法生成可录制帧时会报错。

[场景持久化](/zh/guide/scene-io) · [地形系统](/zh/architecture/terrain-system) · [Gaussian 迁移](/zh/advanced/3dgs-integration) · [Python 绑定](/zh/guide/python)
