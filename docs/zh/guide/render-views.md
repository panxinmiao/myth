---
description: 一次发布场景供多个相机渲染，并为各视图独立保存输出与时序历史。
---

# 多视图渲染与迁移指南

Myth 将场景求值、相机采样、视图渲染和画面展示分开。一个场景更新一次后，可以交给多个相机视图；同一相机也可以用于不同尺寸和 AA 的视图。每个视图只推进自己的渲染历史。

这些接口已用于编辑器主视图、相机监视器、素材详情预览、独立预览宿主和离线镜头渲染。素材预览使用独立场景与相机，共享主视图的 GPU 设备。轨道旋转、缩放和重置只影响该素材的观察视图。内置应用循环管理一个原生窗口，多窗口的创建和调度由宿主应用负责。

## 选择接口

| 需求 | 使用方式 |
| --- | --- |
| 普通单场景单相机 App | 继续使用 `Engine::compose_frame` / `render_active_scene`，默认视图是 `engine.default_view` |
| 单个自定义视图 | 持久保存 `ViewInstance`，调用 `Renderer::begin_view_frame` |
| 同一场景多个镜头 | 一次 `Scene::publish_frame`，多次调用 `Renderer::begin_view`，传入同一份发布结果的引用 |
| 保留两幅可同时展示的图像 | 两个输出 backend；`create_offscreen_view` 复用已初始化的 GPU device/queue |
| 同一 backend 轮流渲染多个视图 | 串行 `begin_view`，每次完成或丢弃 composer 后才开始下一次 |
| 黑边、编辑面板的 clip-space 映射 | `prepare_view_camera` 后调整快照，再 `begin_prepared_view` |
| 同一图像显示到多个区域 | 复用有效 `ViewOutput` 及 backend 纹理，各区域使用 `PresentationViewport` |

`ViewInstance` 必须跨帧保存。每帧新建会获得新的 `ViewId`，历史无法积累。每个视图拥有独立相机提交状态，后端按 ViewId 保留对象、骨骼、Morph 和效果历史。当前 backend 不是通用并行渲染调度器；同一个 `Renderer` 的构图和提交按顺序执行。

原生后台渲染可使用 `OwnedViewExtractor` 提取可传送的视图，并在接收端以 `begin_snapshot_view` 或 `begin_snapshot_surface_view` 准备。调用后者时，窗口请求必须包含当前的 `SnapshotSurfaceTarget`。窗口重建或尺寸变化后，应重新读取目标并生成请求。天空与环境光照使用已有渲染附件时，仍应在持有附件的渲染器上通过普通合成入口渲染。

## 同一发布结果、两个视图

以下片段假定 `main_renderer` 已初始化，场景有 `camera_a`、`camera_b` 两个相机节点。`assets` 是场景所用的 `AssetServer`，`time` 是应用当前的 `FrameTime`。创建渲染器和视图后，在帧之间复用它们。

```rust
use myth::renderer::ViewInstance;
use myth::resources::AntiAliasingMode;

let mut main_view = ViewInstance::new();
let mut monitor_view = ViewInstance::new();
monitor_view.show_helpers = false;
monitor_view.camera_settings.aa_mode = Some(AntiAliasingMode::None);

// 同一个 GPU device/queue，另一个保留输出；不会申请第二个设备。
let mut monitor_renderer = main_renderer.create_offscreen_view(640, 360)?;
```

每个模拟 tick 由应用执行一次更新，然后发布一次供两个视图使用：

```rust
// 若宿主已执行 scene.update，这里不再重复执行。
scene.update(&input, dt);

let frame = scene.publish_frame();
let sample_a = frame.scene().camera(camera_a).unwrap().sample();
let sample_b = frame.scene().camera(camera_b).unwrap().sample();

if let Some(composer) = monitor_renderer.begin_view(
    &frame, &mut monitor_view, &sample_b, &assets, time,
) {
    composer.render();
}
if let Some(composer) = main_renderer.begin_view(
    &frame, &mut main_view, &sample_a, &assets, time,
) {
    composer.render();
}

// 释放只读发布；之后才可编辑 Scene 或执行下一个模拟 tick。
drop(frame);
```

两个渲染调用可以交换顺序。共享的是已求值的场景，任意视图关闭或跳过本帧都不会把另一个视图变成“没有场景提交者”的状态。将两个调用都改用 `sample_a`，就是同一个相机、两个不同输出尺寸/AA 的视图；相机无需克隆。

`SceneFrame` 是受借用约束的当前结果。它不会深拷贝场景，也不会自动执行 Behavior 或动画 tick。发布时会完成必要的派生准备，guard 存活期间不能修改该 Scene。释放 guard 确认 CPU mutation frontier；慢视图如果错过 journal 覆盖范围，会从当前场景安全重新同步。

如果需要同一 backend 串行画两个镜头，也可以这样调用：

```rust
if let Some(composer) = renderer.begin_view(
    &frame, &mut first_view, &sample_a, &assets, time,
) {
    composer.render();
}
let first_output = first_view.output();

// 在这里消费第一幅图像，或用调用方明确管理的输出保存它。
if let Some(composer) = renderer.begin_view(
    &frame, &mut second_view, &sample_b, &assets, time,
) {
    composer.render();
}
```

两个 View 的历史相互独立，默认物理目标仍属于 backend。第二次成功渲染会覆盖同一目标，`first_output` 不会自动保留第一幅图像。不能仅保存一个 `TextureView` 就假定纹理内容不再变化。需要两幅图像同时可用时，前一个例子的独立离屏 backend 是现有的直接做法。

## 相机、分辨率与构图

`Camera::sample()` 读取当前缓存姿态和作者镜头，`sample_for_world(&world)` 可读取一个显式解析的外部姿态。两者都不消费 cut、不推进 jitter。外部姿态发生跳切时，应由来源调用 `Camera::mark_camera_cut()`；连续动画继续使用相机已有的连续更新约定。

视图默认使用 `CameraProjectionFit::MatchOutput`，根据实际输出尺寸求投影。`Engine::resize` 和新多视图接口不改作者相机的 aspect。设置 `view.camera_settings.projection_fit = CameraProjectionFit::PreserveAspect` 可以保留作者比例；这只决定投影，不自动生成黑边。黑边、裁切和最终展示由呈现层或相应 pass 负责。

镜头 AA 默认值仍可以保存在 Camera / 场景文件中。`view.camera_settings.aa_mode` 是逐视图覆盖，`None` 表示继承镜头。TAA 序列、previous、输出尺寸和临时交互不写入场景文档。

高级 clip-space 流程如下：

```rust
let mut camera = renderer.prepare_view_camera(
    &mut view, &sample, frame.scene().id(), (width, height),
).unwrap();

// 在此调整 camera 的投影及对应的 VP/frustum/jitter。
// size 必须是生成 jitter 所针对的像素范围；映射时保持这一约定。

if let Some(composer) = renderer.begin_prepared_view(
    &frame, &mut view, camera, &assets, time,
) {
    composer.render();
}
```

`prepare_view_camera` 返回不可复制的 `PreparedViewCamera`，可以通过 `camera_mut()`（或字段访问）调整 clip-space 映射。它携带私有的尝试标识和目标代次；再次 prepare、abandon、切换 backend 或重建目标后，旧结果会被 `begin_prepared_view` 拒绝，不会提交错误的相机历史。相同尺寸的 `resize` 是 no-op，不重建目标。修改来源、镜头或 AA 时应重新 prepare。普通调用优先使用 `begin_view`。

## 输出复用与输入映射

`ViewOutput` 包含 ViewId、SceneFrameId、目标代次、成功提交序号、尺寸及输出类别。它是描述符，不拥有纹理。`RetainedTexture` 可在 backend 保留且未覆写时复用；`SurfaceTransient` 只属于其原生 Surface 呈现帧，不能当作长期纹理使用。

以下片段在一个离屏 backend 上渲染完成后，将同一输出映射到两个 UI 区域。它不再次调用 render，也不推进场景或 TAA：

```rust
use myth::math::Vec2;
use myth::renderer::{PresentationFit, PresentationViewport, ViewportRect};

if let Some(output) = view.output().filter(|output| renderer.is_output_current(*output)) {
    let large = PresentationViewport::new(
        ViewportRect::new(Vec2::new(20.0, 40.0), Vec2::new(800.0, 500.0)),
        PresentationFit::Contain,
    );
    let small = PresentationViewport::new(
        ViewportRect::new(Vec2::new(850.0, 40.0), Vec2::new(240.0, 160.0)),
        PresentationFit::Contain,
    );
    let texture = renderer.headless_texture().unwrap();
    let large_image = large.content_rect(output).unwrap();
    let small_image = small.content_rect(output).unwrap();
    // 将同一 texture 交给 UI/合成 pass，在两块 image rect 中绘制。
    // Contain 的空白区域由 UI 填充；Cover 需要裁切到外层 rect。

    if let Some(pixel) = small.map_to_output(pointer_position, output) {
        // pixel 是输出纹理的连续物理像素坐标，黑边/区域外输入返回 None。
        // 异步拾取携带 output，应用结果前重新检查 backend token 和 scene_frame。
    }
}
```

呈现矩形和输入位置可以都采用 UI 逻辑点，也可以都采用物理像素；两者单位必须一致。返回值始终按 output 的像素尺寸映射。输出对应的 `scene_frame.scene_id()` 还必须匹配将要接收编辑命令的场景，不能把另一个项目/场景的 NodeHandle 套用到当前场景。

`create_offscreen_view` 的目标使用 `Rgba8UnormSrgb`。对于 `myth_egui` 等按 gamma 空间合成的 UI，创建明确的 `Rgba8Unorm` 采样 view，避免重复 sRGB 解码；目标的渲染 attachment 保持 sRGB 格式。创建纹理 view 不产生图像副本。

## 成功提交、失败与离线积累

成功进入 GPU queue 后，composer 提交该视图的相机、对象和形变历史，并发布新输出 token。queue submission 不等于 GPU 执行已完成；资源退役继续受 GPU 在途生命周期约束。

在 `.render()` 前丢弃 composer 会取消这次 View 尝试。Surface 获取失败或构图/执行未提交也不推进成功历史。不要在调用 `.render()` 前自行调用 `view.commit()`；普通消费者的提交由 renderer 管理。已有有效离屏输出是否仍可展示，以 `Renderer::is_output_current` 为准。

场景暂停后，可以反复渲染同一个 SceneFrame 来积累 TAA：

```rust
view.restart_sequence(); // 确定性的离线采样起点；ViewId 与提交序号不重置。
let frame = scene.publish_frame();
let sample = frame.scene().camera(camera_node).unwrap().sample();
for _ in 0..8 {
    if let Some(composer) = renderer.begin_view(&frame, &mut view, &sample, &assets, time) {
        composer.render();
    }
}
```

循环内不再执行 Scene 更新或场景级 GPU 模拟。`restart_sequence` 清除相机连续性并使下一帧拒绝历史，适用于重复离线截图；普通实时帧不要每次重启。`invalidate()` 用于拒绝当前历史而保持 jitter 序列。View 移动到另一个 backend 时，也会拒绝后者并不存在的 GPU 历史；改变 UI 展示位置则不需要换 backend 或 ViewId。

同一后端上的同一个视图可重绘同一发布代，用于离线采样，但会拒绝早于其最后成功提交的同场景发布代。要提交较早的发布结果或切换离线序列，先重启视图序列，或为该序列创建独立的 `ViewInstance`。

## 高级扩展迁移

普通 `Engine::compose_frame`、`render_active_scene` 和传统 `Renderer::begin_frame` 入口仍可使用。传统 RenderCamera 入口保留旧相机来源身份的兼容语义；需要同源相机多个独立历史时，应迁移到 ViewInstance 路径。

高级扩展需要调整以下边界：

- `ComposerContext.scene` 是已发布的 `SceneInput`，通过 `frame_id()` 读取发布标识。自定义 pass 所需的作者场景数据应在发布时采样，例如通过 `Engine::compose_frame_with` 传入。场景编辑、Behavior、动画和相机姿态修改放到发布之前。
- `Skeleton::prev_joint_matrices` 和 `latch_previous_matrices` 不再提供共享的渲染 previous。Skeleton 保留当前关节求值；需要 previous 的自定义渲染扩展，应按自己的 View 成功提交保存，而不是在模拟 tick 中推进。
- 现有 Mesh Morph 兼容打包接口仍存在；内置新路径从逐视图 previous 生成 GPU 数据，不再依赖主视图修改作者 Mesh 历史。自定义代码不能把 Mesh 上的兼容 previous 当作所有视图的上次成功画面。
- `ExtractedScene::render_items` 使用 `RenderRows`，用 `iter()` 或 `get(index)` 读取。共享发布行不可原位改写，`get_mut(index)` 只接受本视图新增的行。要改写基础网格，应在发布前编辑场景。按同一个绘制索引调用 `ExtractedScene::previous_world_matrix(index)` 获取上一成功提交的模型矩阵。透明附加绘制与来源网格共享历史。新出现的绘制使用当前矩阵。
- `RenderCamera.camera_id` 在新路径代表有效 ViewId。来源身份在 `CameraSample::source_id` 和 `ViewInstance::camera_source_id()`；依赖旧字段识别场景相机的集成需要改用来源身份。
- GPU 模拟的 scene prepare 与 view render 要分开。多镜头不会自动去重用户扩展中任意重复 dispatch；模拟只推进一次，每个镜头分别做必要的剔除、排序和投影。

## 实现与性能边界

同一个提取器为每个场景发布代和资源命名空间复用一份 `RenderWorldFrame`。父渲染器与通过 `create_offscreen_view` 创建的后端共享提取器。基础网格行、选定的资产版本、阴影范围和关节姿势可以复用。两台独立创建的渲染器有各自的提取器，需显式传入同一世界发布才能共用这份数据。

每个视图仍会计算投影、剔除和透明排序，并使用自己上一次成功提交的历史。不同后端即使共享 GPU 设备和队列，也分别维护各自的渲染目标、资源准备状态和部分 GPU 缓存。增加实际渲染的视图会增加工作量。世界采样时间在首次提取时确定，详见[世界更新、提取与渲染](../architecture/three-stage-frame.md)。

例如，仓库中的 GPU 灯光扩展在场景更新时推进一次计时。不同后端仍会使用同一个采样时间，分别执行 `GPU_Field_Generate` 或 `Lumen_Tide_Light_Generate` 来生成各自的缓冲区。

同一 backend 的闲置视图缓存沿用 120 次渲染尝试的回收期限；关闭一个独立离屏 backend 会释放其拥有的缓存。环境缓存按 scene 和 textures/images 资源库分区，待加载资源只能沿用自己库中的有效输出。Streamed SOG 的需求按 backend/view 租约聚合，慢视图保留自己的需求；空帧、场景切换和显式取消只撤销该视图，停止刷新的租约在 30 秒后回收。独立视图仍共享既定的流式内存与调度预算，不保证所有镜头同时驻留最高 LOD。

单视图使用同一提交和历史机制，输出描述符不强制新增离屏纹理、整屏 copy 或合成 pass。具体 CPU/GPU 时间、上传、分配和驻留变化只能由基线比较确认，不能仅凭类型拆分承诺零成本。评估应用性能时应使用相同场景、视图数量和质量配置比较完整帧，不能仅依据微基准。

编辑器素材预览按可见内容加载和渲染，隐藏时停止渲染。模型、3DGS、材质、环境图、纹理和内置白模使用各自的独立静态场景，不执行项目行为或推进动画。可见缩略图逐项生成，保留场景和图像缓存均有容量限制；已淘汰的素材再次进入预览时需要重新加载。缓存与离屏目标会占用额外显存，独立场景仍有资源加载成本。

原生窗口管理仍由现有单窗口 runner 承担。本接口允许呈现层复用图像，但没有自动创建第二个操作系统窗口、处理其 DPI/输入/Surface 或保证跨设备纹理共享。
