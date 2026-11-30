# 世界更新、提取与渲染

一个场景发布代可以有多个视图。主相机、后视镜和编辑器视窗可以使用不同的相机、输出和历史，看到同一代的场景与材质。运行时选择已经完成提取的代，主世界的后续写入在下一次提取时可见。

| 阶段 | 拥有的数据 | 完成条件 |
| --- | --- | --- |
| 世界更新 | 场景、动画、资源和编辑接口 | 完成这一帧的世界变更，发布 SceneFrame |
| 世界提取 | 场景发布代、资源变更记录、上次提取的状态 | 生成可共享的 RenderWorldFrame，确定场景行、蒙皮姿势、资产版本、场景投影物的合并包围盒和 GPU 绘制工作量 |
| 渲染 | 已提取的世界，各视图的相机、历史以及设备资源 | 按视图裁剪、排序、准备 GPU 资源、记录并提交。只有成功提交才推进该视图的历史 |

`SceneFrame` 标识世界更新的发布点。材质支持通过共享句柄写入，因此资源版本在世界提取时确定。从提取完成到最后一个视图释放这一代，已选定的绘制数据始终可用。未修改的内容可以在相邻的代之间共享。渲染第 N 代期间，主世界可以准备第 N+1 代。反压和表面获取等待应单独计时。

Benilla 所用的 Bevy 0.18.1 在主线程执行提取，将 RenderApp 交给渲染线程，再开始下一次主世界调度。这个同步点给 Myth 提供了参照，重叠时间取决于同步点两侧的实际工作量。[Bevy 0.18.1 的流水线实现](https://github.com/bevyengine/bevy/blob/v0.18.1/crates/bevy_render/src/pipelined_rendering.rs)

## 已迁移的入口

- 显式提取使用 `OwnedViewExtractor::extract_world`。同一个 `RenderWorldFrame` 可以调用多次 `view(&camera)`。创建普通相机包只需要相机采样和这一代世界。
- `Renderer::extract_view`、`extract_views` 和后台工作线程的普通快照共用世界提取及渲染安装逻辑。同一提取器在同一场景发布代和资源命名空间复用结果。相机的投影、裁剪、透明排序和历史按视图计算。
- 首次成功发布时确定世界采样时钟，可用 `RenderWorldFrame::sample_time()` 读取。着色器的 `time`、`delta_time` 和普通视图的地形变形使用这份采样。同代重绘仍可传入新的 `frame_count`，用于本次请求的诊断、GPU 计时归因及地形上传额度。`world.view(camera)` 默认沿用发布时的帧号。接收端用单调时间管理资源驻留，每次有效渲染尝试推进资源帧序号，每个相机在成功提交后推进历史。
- 父渲染器及其 `create_offscreen_view` 创建的视图共享提取器，同一个 `OwnedViewExtractor` 的 `extract_world`、`capture` 也共享各自的发布。建立独立渲染器、使用不同提取器或跨线程消费时，应传递同一份 `RenderWorldFrame` 或从它创建的视图包，以共享同一份资产。单独的 `SceneFrameId` 只标识场景发布进度。
- 材质存储记录注册和原位编辑。每个提取器独立消费变更记录。首次提取和记录缺口会重新核对所选材质。提取遇到重叠写入时可以重试，已经交给渲染端的代继续使用原值。
- 就绪地形页带有渲染设备的驻留信息。带地形的后台视图通过已有的只读页发布接口提取。地形和附加绘制显式提供所需资源，附加绘制从指定 `RenderWorldFrame` 取得基础网格和姿态，已选资源保持该代的版本。普通入口在世界提取结束时释放提取器的锁。
- 普通合成入口 `begin_frame`、`begin_view` 和 `begin_prepared_view` 直接使用这一代的基础网格行表、已选资产和姿势。相机之间对材质的编辑在下一次世界提取时生效。需要随默认视图发布应用数据时，可用 `Engine::compose_frame_with` 在同一份 `SceneFrame` 采样。
- 透明附加绘制在该代的首次提取时声明。普通入口使用 `ViewWorld::with_transparent_companions`，默认相机可用 `Engine::compose_frame_with_companions`。显式提取使用 `OwnedViewExtractor::extract_world_with_transparent_companions`。所有相机及后台快照共享已接受的绘制行、材质版本和纹理内容。首次提取时尚未就绪的绘制在下一代重新选择，同一代追加新的声明会被拒绝。
- 透明排序扩展通过 `TransparentOrderView` 取得发布标识、相机和实际接受的绘制。用 `world_transform(i)` 和 `is_companion(i)` 读取第 i 个绘制的姿势及角色。模型父级等应用数据应在提取时采样。
- `RenderWorldFrame` 持有节点到渲染行的索引。新建视图、连续增量和断档恢复都安装该代的同一索引。成员变化会发布新的地址映射，仍在渲染旧代的视图可以继续使用旧地址。裁剪、排序、上一次成功提交的姿势仍由每个视图管理。

每次世界提取维护一份场景阴影包围盒和基础 GPU 绘制工作量。阴影范围包括参与投影的网格和 Gaussian。视图直接读取它，另行合并该视图就绪地形页的投影范围。首次使用某一代的视图直接引用该代的行表。连续接收发布时，视图按增删和变换记录更新运动历史。错过一代时，视图对照上次成功提交的行页，只检查发生变化的页。GPU 资源按渲染端自己的消费进度同步。

共享网格行只保存当前模型矩阵。只有当前矩阵与上次成功提交时不同，视图才按节点保存旧矩阵，绘制准备通过 `ExtractedScene::previous_world_matrix(index)` 读取对应绘制的上一姿态。新网格和静止网格使用当前矩阵。透明附加绘制沿用源网格的历史，过程生成的地形行使用自身矩阵。提交成功后清除已结算的记录，取消或获取表面失败时保留原提交基线。

世界提取从已发布的网格依赖中取得去重的骨骼集合。每代只核对这些骨骼的关节矩阵版本，成员和版本都相同时复用整张姿态表。渲染端按姿态表本身识别已安装的当前姿态，多个相机读取同一张表只安装一次。交错使用其他发布代时按需切换，上一提交的运动历史仍由各相机维护。

## 原生调度与可选优化

普通 `App` 和 `Renderer` 同步调度。两种原生流水线都由应用主动创建：

- `NativeFramePipeline` 使用 `NativeFrameMode::Pipelined` 将下一次世界更新交给工作线程。当前视图的合成及窗口呈现仍在调用线程。下一次 `world_mut()` 等待更新返回，`finish()` 等待线程退出并返回最终世界。`NativeFrameMode::Synchronous` 在调用线程依次绘制和更新，便于做同入口对照。
- `myth::renderer::native_pipeline::NativeRenderWorker` 在另一个线程创建并持有渲染器。应用先提取 `OwnedViewSnapshot`，再把自有数据入队。队列可让一个包等待当前绘制。事件循环可用 `try_submit` 保留被拒绝的包，再根据应用的丢帧和反压策略处理。`submit` 可能等待队列。`NativeRenderReceipt` 表示回调返回，GPU 完成与物理显示需要分别观测。
- `parallel_animation` 和 `parallel_transforms` 分别编译原生并行路径。运行时还需在场景上启用 `parallel_animation_sampling` 与 `parallel_world_transforms`，两项默认关闭。多动画混合器在调用线程按原顺序写回姿势，小批量或稀疏变换沿用串行路径。
- 后台管线编译从 `Renderer::set_pipeline_compilation_mode` 显式选择，默认同步。管线待编译时，本次提交可能先跳过相关绘制。加载遮罩和单次截图可用 `pipeline_compilation_status()` 检查准备状态。驱动管线缓存由 `driver_pipeline_cache` feature 请求，仅在适配器支持时启用。
- 窗口呈现默认使用 `vsync` 选择的 Auto 模式。通过 `set_surface_present_mode_override` 强制选择具体模式之前，宿主需确认当前 Surface 支持该模式。需要在不同窗口后端间移植时可保留 Auto 模式。
- 诊断使用 `frame_timeline` feature，并设置 `MYTH_FRAME_TIMELINE` 输出路径。测发布版帧耗时宜另跑关闭诊断的同配置构建。`App::with_max_frame_delta` 限制传给更新的单帧 dt，默认 100 ms，并不控制呈现帧率。生命周期恢复后的首次更新仍用零 dt。

## 性能验证

对比同步调度与流水线时应固定引擎和应用提交、窗口尺寸、图形后端、质量、帧率限制、预热以及输入路线。单独记录世界更新、提取、等待队列、提交和 GPU 完成，才能看出两段是否真正重叠。长帧、排队深度和第一次响应会影响手感，即使平均提交间隔下降也应复查。相机采样至 `Present` 返回可以定位 CPU 路径上的延迟。测量输入到屏幕发光需要独立的观测手段。
