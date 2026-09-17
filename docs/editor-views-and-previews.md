# 编辑器视图、素材预览与多窗口

本文记录当前能力及后续设计。场景发布、相机采样、持久视图及逐视图历史已接入编辑器主视口和相机画中画；**素材面板内的交互预览和原生多窗口尚未实现**。基础抽象见[场景、相机、视图与窗口的组合模型](render-view-architecture.md)，现有公共接口和迁移示例见[多视图使用指南](render-views.md)。后续素材预览和可分离窗口使用这套基础设施。

## 概念与当前实现

| 概念 | 应承担的职责 | 当前状态 |
| --- | --- | --- |
| 应用宿主 | 事件循环、窗口管理、任务和帧调度 | `AppRunner` 只管理一个窗口 |
| Engine / 场景会话 | 资源、场景、逻辑与动画更新 | `Engine` 本身不依赖窗口；当前便利接口也持有一个主 Renderer、输入状态和帧时钟 |
| 渲染视图 | 指定场景与相机，解析输出尺寸、渲染配置并维护时间历史 | `ViewInstance` 持有稳定身份、相机覆盖与提交状态；backend 管理输出及 GPU 历史。`core::view::RenderView` 继续表示 pass 的剔除子视图 |
| Renderer | 执行渲染，管理图、资源缓存和各类 pass | 同一设备上可以创建多个实例；目前每个实例仍持有较完整的缓存与功能状态 |
| 原生窗口 | Surface、输入、DPI、显示与关闭生命周期 | 标准 runner 和 `myth_egui` 尚未接入多个原生窗口 |

一个窗口可以显示多个渲染视图；一个应用也可以管理多个窗口。因此 **App、Window、Scene、RenderView 不应保持一一对应关系**。独立“上下文”需要具体区分：每个视图需要明确的相机绑定/解析结果和独立渲染历史，可以共享同一相机来源；每个窗口需要自己的 Surface 和输入。这些都不要求重新创建设备或 Engine。

当前依据：

- [`Engine`](../crates/myth_app/src/engine.rs) 是可由窗口或 headless 宿主驱动的协调器，持有 AssetServer、SceneManager、Renderer 和输入。
- [`AppRunner`](../crates/myth_app/src/winit/mod.rs) 保存单个 `Window`，事件处理忽略传入的 `WindowId`，窗口重绘同时驱动一次逻辑更新。直接增加第二窗口会涉及输入、时钟、Surface 恢复和退出语义，不能只复制窗口创建代码。
- [`Renderer::create_offscreen_view`](../crates/myth_render/src/renderer.rs) 创建独立 Renderer，但通过 [`WgpuContext`](../crates/myth_render/src/core/context.rs) 共享已有 device/queue，不申请第二个 GPU 设备。
- [`ViewInstance`](../crates/myth_render/src/view.rs) 将相机来源、视图提交历史和输出身份分开；`ViewOutput` 描述已有输出，`PresentationViewport` 负责其展示区域及输入映射。刷新调度仍由调用方管理。
- [`CameraMonitorRenderer`](../demo_apps/editor/src/viewport/monitor_render.rs) 使用持久视图和共享设备的离屏 backend；[`编辑器渲染入口`](../demo_apps/editor/src/app/lifecycle.rs) 只发布一次 `SceneFrame`，供主视口和监视器共同消费。[`应用接线`](../demo_apps/editor/src/app/camera_monitor.rs) 将 GPU texture 直接交给 egui，无逐帧 CPU 回读。
- [`UiPass::end_frame`](../crates/myth_egui/src/lib.rs) 目前只处理一套窗口的 UI 输出，没有消费 `FullOutput::viewport_output` 来创建和驱动原生窗口。Project library、Greybox library 的 `egui::Window` 是应用窗口内的面板。

egui 文档把原生窗口称为 *viewport*，容易与本文的“渲染视图”混淆。多原生窗口需要集成层处理窗口输出、输入与重绘，单独调用 egui 的窗口 API 不足以完成接入。参见 [egui viewport 集成说明](https://docs.rs/egui/latest/egui/viewport/index.html)。具体实现应以仓库锁定的依赖版本为准。

## 当前离屏接口与共享边界

`create_offscreen_view` 创建具有保留输出的普通渲染 backend，可以消费主场景或独立素材场景。为它持久保存 `ViewInstance`，通过 `begin_view` 消费已发布的 `SceneFrame`，或通过 `begin_view_frame` 使用单视图便利入口。新接口不再区分 owner/observer，也不要求主 Renderer 最后渲染。

当前实现已分离两类完成边界：

1. **场景发布**：`Scene::publish_frame` 完成必要的派生准备并借用同一 Scene 和 mutation batch；释放 guard 时确认 CPU mutation frontier，与某个视图是否存在、是否成功提交 GPU 工作无关。发布不推进动画或 Behavior，也不深拷贝整个场景。错过 journal 覆盖范围的慢视图从当前场景安全重新同步。
2. **视图历史**：相机、刚体、骨骼和 Morph 的 rendered previous 按各 View 上次成功的 GPU 提交维护。失败或丢弃构图不推进该视图历史，也不会改写另一个视图的基线。

主视口与 Camera monitor 已是消费同一发布结果的两个普通视图，可以交换渲染顺序；不再通过对 Morph 每帧 camera cut 来回避共享历史。Helper 由 `ViewInstance::show_helpers` 显式控制，监视器将其关闭。暂停场景时可重复渲染同一发布结果，使各视图的 AA 独立积累。原生窗口的独立关闭、隐藏与恢复调度仍属于后续窗口集成。

同一 backend 可以串行渲染多个持久视图，但默认写同一个物理目标；后一次成功渲染会使之前的 `ViewOutput` 失效。需要同时展示多幅画面时，保留各自的离屏 backend，或由调用方显式保存输出。复制 `ViewOutput` 或 `TextureView` 不会保存将被覆盖的纹理内容。多个展示区域复用一幅仍有效的输出，不需要再次执行场景更新或视图渲染。

场景发布共享作者数据和当前求值 pose，各 backend 仍维护自己的增量 RenderWorld 与部分资源缓存；目前没有把所有相机无关的 CPU 渲染事实集中提取一次。共享设备也不代表全部 GPU 资源共享：resource manager、pipeline、shadow、IBL、Gaussian 等缓存仍有独立所有权。大量视图和缩略图前，需要继续测量显存与初始化成本，再按资源和提交生命周期拆分共享缓存；不要求先增加 crate。

自定义 GPU 扩展仍需自行区分场景模拟和逐视图工作。`SceneFrame` 不会自动去重扩展在每次构图时注入的任意 dispatch；内置兼容 GPU 灯光扩展目前也按 backend 生成灯光缓冲。Behavior/动画只由场景更新推进，不等于所有 GPU prepare 已集中执行一次。相关正确性与实测范围见[验证记录](render-view-validation.md)。

## 素材窗口预览

首版在 Project library 和 Greybox library 的详情区提供预览，不替换用户正在编辑的主视口。

| 素材 | 预览内容与交互 |
| --- | --- |
| GLTF/GLB、白模 | 隔离场景、自动取景、拖动旋转、滚轮缩放、Fit / Reset；模型动画可显式选择播放 |
| 3D Gaussian | 使用引擎现有 Gaussian 加载和渲染路径，支持自动取景与旋转；区分加载失败与缺少有效边界 |
| 标准材质 | 复用已有[材质球场景构造](../demo_apps/editor/src/assets/materials/library.rs)，可切换球体/平面及预览照明 |
| 颜色/数据贴图 | 二维缩放、尺寸与颜色空间信息；数据图按通道查看，不把法线或粗糙度当作颜色贴图处理 |
| HDR/EXR 环境 | 曝光可调的全景图；后续提供照明球，分别检查背景与 IBL 效果 |

首版沿用 Scene IO 的隔离 `LoadedScene` / `AssetServer` 加载流程，持有独立的场景、相机、动画时间和渲染状态，GPU device/queue 共享。当前 [`LoadedScene::instantiate_with_policy`](../crates/myth_scene_io/src/runtime.rs) 会创建独立 AssetServer；CPU 资源共享和去重放到后续按测量结果优化，避免把加载管线重构作为首版前置条件。默认静止，不运行用户 Behavior，不改变作者场景、选择、Undo 或场景播放时间。任意自定义着色器和项目专用渲染扩展不自动视为可预览：缺少注册能力时给出明确说明，项目代码仍通过独立预览宿主运行。

UI 只发送选择和输入意图，应用层在绘制闭包外加载与调度。加载任务带项目、素材 ID、revision 和请求代次；快速切换素材、关闭面板或切换项目后，过期任务不能安装结果。缺少边界时允许手动导航或显示诊断，不将未知尺寸当成有效测量。

鼠标拖动和滚轮只送往正在操作的预览区域；主视口不能同时移动镜头、拾取或操作 Gizmo。输出大小按实际像素、DPI 与预览预算计算；resize、素材切换、镜头重置和设置变更重置相应历史。UI texture 注册与释放使用代次检查，并沿用现有相机监视器的 sRGB 输出/采样契约，避免双重颜色转换。

先共用一个活跃交互预览，两个库同时打开时以当前操作的详情区为活跃目标，另一个保留最近图像或缓存缩略图。保留图像必须使用独立快照/缓存纹理，不能继续引用活跃预览正在覆写的同一输出。静态素材按需渲染，AA 历史可在有限帧内收敛；交互和动画播放时限帧刷新。窗口隐藏后停止刷新，关闭或替换素材时释放无用资源，不为每个列表条目保留一套 Renderer。

缩略图随后用队列生成，缓存键包括稳定素材 ID、revision、预览策略版本、尺寸和影响画面的设置。缓存属于项目本地派生数据，不能写进素材索引或增加素材 revision。未来 Agent 可通过同一预览服务按登记 ID 检查素材，图像结果携带来源与版本；首版查询和使用工具不因此自动增加新的权限。

## 多窗口的后续边界

素材预览完成后，可按双屏工作区、独立相机监视器或分离素材窗口的需求扩展原生窗口。建议保留单个应用事件循环与共享 GPU 设备，管理多个窗口记录：

- `WindowId` 对应窗口、Surface、尺寸、DPI、焦点、输入捕获、显示状态和恢复状态；按窗口路由事件。winit 的[事件说明](https://docs.rs/winit/latest/winit/)也明确要求使用 `WindowId` 区分事件来源。
- 场景更新由应用/场景会话的时钟驱动一次，窗口重绘读取同一次求值结果。不能每增加一个窗口就多推进一次动画或行为。
- 关闭工具窗口只销毁该窗口；关闭主窗口沿用项目退出流程。一个窗口最小化或 Surface 失效，不应令其他可见窗口停止工作；应用级 suspend 与单窗口 occlusion 分开处理。
- `myth_egui` 增加原生 viewport 输出接线，以及每窗口的 egui-winit 状态、DPI 和绘制输出。可共享 egui Context 与 UI 资源，确保共享 texture 的更新/释放不会使其他窗口引用失效。
- 新窗口 Surface 需验证与所选 adapter/device 的兼容性；不兼容时保留嵌入面板并给出诊断。跨显示器 DPI、输入焦点转移和 Surface 恢复均应独立测试。

目标关系如下；图中的 View/Window 管理层是设计方向，不是已经存在的公共 API：

```mermaid
flowchart TD
    App[应用宿主：任务、事件循环、帧调度]
    App --> Sessions[场景会话：内容与一次求值]
    App --> Windows[窗口管理：输入、DPI、Surface]
    Sessions --> Views[渲染视图：相机、配置、目标与历史]
    GPU[共享 GPU device / queue] --> Views
    Views --> Images[离屏图像]
    Images --> Windows
```

独立 Rust 项目预览宿主继续作为进程隔离边界，负责运行重新编译的用户行为。工具子窗口不替代这一机制，也无需为了查看一个素材创建新 Engine、重新编译项目或重启播放会话。

## 实施顺序与验收

1. **统一场景/视图基础（已接入）**：CameraSample、ViewInstance、场景发布和逐视图提交历史已用于主视口、画中画、独立预览宿主及离线镜头渲染。同相机不同尺寸/AA、快慢视图、失败提交等验收范围见[验证记录](render-view-validation.md)；原生窗口可见性和事件调度留到窗口阶段。
2. **素材详情预览**：独立素材场景使用同一套视图接口。先接模型/白模和真实材质球，再接 3DGS、二维贴图、HDR 与动画控制。验证导入后无需放入作者场景即可查看；加载失败、取消、切项目、resize 和关闭不会串状态或引用旧 texture；长时间浏览资源用量可回落。
3. **缩略图与资源优化**：接入队列、历史失效和按需刷新；按测量结果拆分共享缓存。重复展示同一输出不增加一次场景渲染。
4. **可分离原生窗口**：补齐 AppRunner 和 myth_egui 多窗口集成；测试两个窗口不同 DPI、连续 resize、焦点转移、隐藏恢复和独立关闭，并保留现有单窗口应用入口。

基础设施接入与后续素材 UI、窗口集成分别验收；本文的后续设计不代表素材实时预览或原生多窗口已交付。
