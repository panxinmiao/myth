# 世界更新、提取与渲染

一个场景发布代可以有多个视图。主相机、后视镜和编辑器视窗可以使用不同的相机、输出和历史，看到同一代的场景与材质。运行时选择已经完成提取的代，主世界的后续写入在下一次提取时可见。

| 阶段 | 拥有的数据 | 完成条件 |
| --- | --- | --- |
| 世界更新 | 场景、动画、资源和编辑接口 | 完成这一帧的世界变更，发布 SceneFrame |
| 世界提取 | 场景发布代、资源变更记录、上次提取的状态 | 生成可共享的 RenderWorldFrame，确定该代的绘制数据、资产版本和蒙皮姿势 |
| 渲染 | 已提取的世界，各视图的相机、历史以及设备资源 | 按视图裁剪、排序、准备 GPU 资源、记录并提交。只有成功提交才推进该视图的历史 |

`SceneFrame` 标识世界更新的发布点。材质支持通过共享句柄写入，因此资源版本在世界提取时确定。从提取完成到最后一个视图释放这一代，已选定的绘制数据始终可用。未修改的内容可以在相邻的代之间共享。渲染第 N 代期间，主世界可以准备第 N+1 代。

## 应用入口

- 显式提取使用 `OwnedViewExtractor::extract_world`。同一个 `RenderWorldFrame` 可以调用多次 `view(&camera)`。创建普通相机包只需要相机采样和这一代世界。
- `Renderer::extract_view`、`extract_views` 和后台工作线程的普通快照共用世界提取及渲染安装逻辑。同一提取器在同一场景发布代和资源命名空间复用结果。相机的投影、裁剪、透明排序和历史按视图计算。
- 首次成功发布时确定世界采样时钟，可用 `RenderWorldFrame::sample_time()` 读取。着色器的 `time`、`delta_time` 和普通视图的地形变形使用这份采样。同代重绘仍可传入新的 `frame_count`，用于本次请求的诊断、GPU 计时归因及地形上传额度。`world.view(camera)` 默认沿用发布时的帧号。每个相机在成功提交后推进历史。
- 父渲染器及其 `create_offscreen_view` 创建的视图共享提取器，同一个 `OwnedViewExtractor` 的 `extract_world`、`capture` 也共享各自的发布。建立独立渲染器、使用不同提取器或跨线程消费时，应传递同一份 `RenderWorldFrame` 或从它创建的视图包，以共享同一份资产。单独的 `SceneFrameId` 只标识场景发布进度。
- 带地形的后台视图需要提供就绪的地形页。附加绘制使用指定 `RenderWorldFrame` 中的基础网格、姿态和资源版本。
- 普通合成入口 `begin_frame`、`begin_view` 和 `begin_prepared_view` 直接使用这一代的基础网格行表、已选资产和姿势。相机之间对材质的编辑在下一次世界提取时生效。需要随默认视图发布应用数据时，可用 `Engine::compose_frame_with` 在同一份 `SceneFrame` 采样。
- 透明附加绘制在该代的首次提取时声明。普通入口使用 `ViewWorld::with_transparent_companions`，默认相机可用 `Engine::compose_frame_with_companions`。显式提取使用 `OwnedViewExtractor::extract_world_with_transparent_companions`。所有相机及后台快照共享已接受的绘制行、材质版本和纹理内容。首次提取时尚未就绪的绘制在下一代重新选择，同一代追加新的声明会被拒绝。
- 透明排序扩展通过 `TransparentOrderView` 取得发布标识、相机和实际接受的绘制。用 `world_transform(i)` 和 `is_companion(i)` 读取第 i 个绘制的姿势及角色。模型父级等应用数据应在提取时采样。

同一份 `RenderWorldFrame` 中的视图共享当前资产、网格变换和骨骼姿势。裁剪、排序和运动历史则分别计算。绘制准备可用 `ExtractedScene::previous_world_matrix(index)` 读取该视图上次成功提交的模型矩阵。新网格和静止网格使用当前矩阵，透明附加绘制沿用源网格的历史。

## 原生调度与可选优化

普通 `App` 和 `Renderer` 同步调度。两种原生流水线都由应用主动创建：

- `NativeFramePipeline` 使用 `NativeFrameMode::Pipelined` 将下一次世界更新交给工作线程。当前视图的合成及窗口呈现仍在调用线程。下一次 `world_mut()` 等待更新返回，`finish()` 等待线程退出并返回最终世界。`NativeFrameMode::Synchronous` 在调用线程依次绘制和更新，便于做同入口对照。
- `myth::renderer::native_pipeline::NativeRenderWorker` 在另一个线程创建并持有渲染器。应用先提取 `OwnedViewSnapshot`，再把自有数据入队。队列可让一个包等待当前绘制。事件循环可用 `try_submit` 保留被拒绝的包，再根据应用的丢帧和反压策略处理。`submit` 可能等待队列。`NativeRenderReceipt` 表示回调返回，GPU 完成与物理显示需要分别观测。
- `parallel_animation` 和 `parallel_transforms` 分别编译原生并行路径。运行时还需在场景上启用 `parallel_animation_sampling` 与 `parallel_world_transforms`，两项默认关闭。多动画混合器在调用线程按原顺序写回姿势，小批量或稀疏变换沿用串行路径。
- 后台管线编译从 `Renderer::set_pipeline_compilation_mode` 显式选择，默认同步。管线待编译时，本次提交可能先跳过相关绘制。加载遮罩和单次截图可用 `pipeline_compilation_status()` 检查准备状态。驱动管线缓存由 `driver_pipeline_cache` feature 请求，仅在适配器支持时启用。
- 窗口呈现默认使用 `vsync` 选择的 Auto 模式。通过 `set_surface_present_mode_override` 强制选择具体模式之前，宿主需确认当前 Surface 支持该模式。需要在不同窗口后端间移植时可保留 Auto 模式。
- 诊断使用 `frame_timeline` feature，并设置 `MYTH_FRAME_TIMELINE` 输出路径。测发布版帧耗时宜另跑关闭诊断的同配置构建。`App::with_max_frame_delta` 限制传给更新的单帧 dt，默认 100 ms，并不控制呈现帧率。生命周期恢复后的首次更新仍用零 dt。

## 诊断调度与延迟

评估应用是否适合流水线时，先用相同场景和画质对比两种调度。分别查看世界更新、提取、排队、表面获取、提交和 GPU 完成的时间，并结合长帧和队列深度判断是否有实际重叠。相机采样至 `Present` 返回反映这一段 CPU 路径的延迟。测量输入到屏幕发光的延迟时，需要另外观测显示端。
