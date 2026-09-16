# 场景、相机、渲染视图与窗口的组合模型

状态：核心多视图接口及主要消费者迁移已实现。本文继续定义目标边界；`SceneSession`、`CameraSource` 和独立 `RenderTarget` 等名称仍表示职责，不应全部理解为已有公共类型。当前可调用接口、使用示例和迁移说明见[多视图使用指南](render-views.md)，实测和验收范围见[验证记录](render-view-validation.md)。素材详情 UI 与原生多窗口属于后续接入，范围见[编辑器预览设计](editor-views-and-previews.md)；单视图性能要求仍遵循[重构评估](render-view-refactor-assessment.md)。

## 六种独立职责

| 概念 | 持有什么 | 不持有什么 |
| --- | --- | --- |
| Scene / SceneSession | 对象与组件、动画和行为、模拟时钟、资源引用、当前求值结果；会话负责更新和发布 | 窗口、显示区域、某个视图的 TAA 或“上一次画面” |
| Camera / CameraSource | 镜头定义及姿态来源；场景节点相机从已求值节点读取姿态，编辑相机可使用外部姿态 | 输出纹理、窗口、视图帧计数和时间历史 |
| ViewInstance | 稳定 ViewId、场景与相机绑定、渲染设置、输出规格、刷新策略和独立 ViewState | 场景模拟的所有权、原生窗口的生命周期 |
| RenderTarget / ViewOutput | 渲染输出的附件、尺寸、格式、资源代次与有效帧标识 | 相机定义、场景更新、UI 焦点 |
| PresentationViewport | 输出图像在容器中的显示区域、缩放/裁切/黑边规则和输入坐标映射 | 必须独立运行的 Renderer 或场景 |
| Window | 原生窗口、Surface、DPI、输入、可见性和呈现生命周期 | 必须专属的 Engine、场景、相机或 GPU 设备 |

每个运行时 SceneInstance 有唯一的更新权威。视图和窗口可以共同引用它，不另行取得该场景的模拟所有权。Renderer 是执行这些渲染工作的服务，GPU device/queue 是共享基础设施。一个 ViewInstance 是否由一份独立 RendererState 实现，属于后端实现选择，不构成“一个相机一个 Renderer”或“一个窗口一个 Engine”的公共约束。

日常说的“编辑器视口”通常组合了 ViewInstance、输出图像、PresentationViewport 和交互控制器。需要区分它们：移动显示区域不等于修改镜头，重复展示图像不等于再次渲染。底层 raster viewport/scissor、egui 的原生 viewport 也不作为上述概念的别名。

当前 [`core::view::RenderView`](../crates/myth_render/src/core/view.rs) 已经存在，但表示主相机/阴影等 pass 的投影与剔除子视图，缺少持久 ViewId、目标绑定和输出历史。保留它的内部职责；持久输出视图使用独立的 `ViewInstance` 类型，避免名称相同却语义不同。

## 组合关系

ViewInstance 通过引用选择 SceneFrame 和 CameraSample，输出到逻辑 RenderTarget；呈现层把 ViewOutput 放进零个、一个或多个展示区域。

| 情况 | 表达方式 |
| --- | --- |
| 同场景双相机画中画 | 同一 SceneFrame + 两个 CameraSample → 两个 ViewInstance → 两份输出 → 同窗口两个展示区域 |
| 同相机不同尺寸/AA | 同一 SceneFrame + 同一相机来源 → 两个 ViewInstance，各自解析投影、尺寸、AA 与历史 |
| 同一画面在两个窗口显示 | 一个 ViewInstance 渲染一次 → 同一有效输出供两个窗口呈现，不重复渲染 |
| 两个窗口需要不同分辨率的同一镜头 | 同一相机来源 → 两个 ViewInstance，各自目标尺寸；不因 WindowId 改变相机身份 |
| 主场景与素材预览并存 | 两个 SceneSession 各自按自己的策略求值 → 各自视图；可以在同一窗口内展示 |
| 材质球、缩略图或离线导出 | 独立临时场景或指定 SceneFrame → 离屏输出；可以没有窗口 |
| 工具面板从主窗口分离 | 改变 PresentationViewport 的承载窗口；输出规格不变时可保留 ViewId、目标与历史 |

每个独立渲染视图拥有自己的逻辑输出，逻辑输出不强制新增离屏纹理。单窗口单视图保留现有 Surface 输出、RDG 转发折叠和已有中间附件复用，不为多视图抽象增加一次整屏 copy/合成。画中画、素材预览或跨窗口复用确实需要可采样图像时，才按需求物化离屏输出。直接输出 Surface 的结果仅在当前呈现帧有效；需要保留或交给多个消费者的输出使用具有相应生命周期的纹理。后续 atlas 或多个视图写同一区域必须显式声明合成、清除、加载与顺序。物理纹理池复用需尊重历史和消费者生命周期。

相机定义可以跨场景复用；节点姿态引用仍带场景身份。将场景 A 的节点相机用于场景 B 时，必须显式解析 A 的已发布姿态，并约定坐标映射与时间来源。普通接口优先支持目标场景的节点相机或外部相机样本，不能把无效 NodeHandle 当作“自由组合”。

## 相机定义与视图状态分开

Camera 保存透视/正交参数、裁剪/照明深度范围和镜头构图比例等作者数据。AA、曝光等可以继续由镜头保存渲染默认配置，便于制作；配置的存放位置不决定运行时历史的归属。

CameraSource 是可求值的来源，例如场景相机节点、编辑器导航相机、素材 Orbit 相机，或离线调用者提供的镜头与姿态。CameraSample 是对来源的只读求值结果，包括镜头、世界姿态、来源身份和连续性版本；读取它不推进动画、不增加 TAA 帧计数，也不消费一次性的 camera-cut 标记。

ViewState 保存该视图的 jitter 序列、上次成功渲染的相机矩阵、AA/曝光历史、HiZ/遮挡等逐视图缓存，以及该视图实际使用的对象/骨骼/Morph 历史。相机跳切用来源的 cut epoch 表达，每个视图分别观察该版本；一个视图读取相机不能使另一个视图遗漏跳切。

渲染分辨率属于视图。Camera 可以保持作者指定的 sensor gate/aspect；视图显式选择固定构图加黑边，或按目标尺寸解析投影等 fit 策略。Window resize 不直接改写共享 Camera 的 aspect。展示层也可只缩放既有输出，此时无需改渲染分辨率或重置历史。

设置解析按项目/场景默认、镜头默认、视图覆盖的明确顺序得到有效配置，再检查设备能力。默认值和作者参数可持久化；ViewState、GPU 历史和窗口内的临时交互不写入 SceneDocument。编辑器视图偏好归工作区。

## 场景只求值一次，视图独立渲染

需要分开三个时间域：

- **模拟 tick / SceneFrame**：场景会话按自己的时钟执行动画、Behavior、物理及其他状态更新，完成层级与当前骨骼/Morph 求值后发布帧结果。多个固定模拟 tick 可以对应一次发布；暂停时可以重复使用同一 SceneFrame。
- **ViewFrame**：每个视图按刷新需求渲染，引用明确的 SceneFrame 和 CameraSample。同一场景结果可以用于多个镜头，也可以被重复渲染以收敛 TAA。
- **PresentationFrame**：窗口展示已有输出。系统重绘、移动窗口或将同一纹理放到另一处，不自动推进场景或视图历史。

建议管线为：

```mermaid
flowchart LR
    Update[场景会话更新] --> Frame[只读 SceneFrame]
    Frame --> A[View A + 独立状态]
    Frame --> B[View B + 独立状态]
    CA[CameraSample A] --> A
    CB[CameraSample B] --> B
    A --> TA[Output A]
    B --> TB[Output B]
    TA --> Main[主窗口：区域 1]
    TB --> Pip[主窗口：区域 2]
    TB --> Other[第二窗口：展示同一输出]
```

同场景双相机的调用语义如下，代码仅展示职责顺序：

```text
scene_scheduler.advance(scene, simulation_time)  // 场景会话负责需要的更新
frame = scene_publisher.publish(scene)           // 不依赖某个主视图

camera_a = resolve_camera(source_a, frame)
camera_b = resolve_camera(source_b, frame)
output_a = render(view_a, frame, camera_a, target_a)
output_b = render(view_b, frame, camera_b, target_b)

present(window_1, region_main, output_a)
present(window_1, region_pip,  output_b)
present(window_2, region_full, output_b)           // 复用，不再 render
```

SceneFrame 是版本化的只读渲染输入，不要求每帧深拷贝整个 Scene。可以使用受控借用、共享不可变块和按需版本化的 CPU/GPU 数据。发布边界之前完成所有必需的派生求值；发布后视图不能通过渲染入口修改作者 Scene。运行时资源需连同 AssetServer/资源命名空间身份一起解析，防止不同素材预览使用相同局部句柄时串资源。

场景数据同步和视图准备也必须拆开：相机无关的对象、当前姿态、材质与光源事实可共享；剔除、相机相关灯光筛选、CSM、LOD 和 Gaussian 排序等按视图生成。当前 extract 同时包含二者，不能把整个现有 extract 只运行一次后直接用于所有镜头。

## 三个不同的完成边界

1. **场景同步完成**：发布者成功将 Scene 的变更同步为可供视图读取的 SceneFrame 后，确认相应 CPU mutation cursor。该确认不依赖某个镜头可见、不表示 GPU 上传/绘制已经成功。失败保留上一个完整发布结果，不能提前丢失待同步变更。
2. **视图提交完成**：该视图的有效绘制工作成功进入 GPU queue 后，提交其 ViewHistory、jitter 序号和所使用的资源版本；编码失败、放弃构图或提交前目标获取失败，不推进“上次成功渲染”。缓存写入也须遵守实际依赖和提交结果。
3. **窗口呈现**：呈现层消费有效输出，维护窗口/Surface 的状态。已提交的离屏帧不会因为某个窗口呈现失败而回滚，其他窗口仍可使用它。资源真正释放和物理内存复用继续受 GPU in-flight 生命周期保护，不能把 queue submission 当作执行完成。

GPU 设备丢失会使设备代次及相关视图历史失效，场景作者数据与镜头定义保留。单窗口最小化、关闭或 Surface 恢复不改变其他窗口的状态；是否暂停没有消费者的场景是显式会话策略，而非“主窗口消失就失去场景提交者”。

“场景状态唯一”指当前场景求值有唯一权威，不表示所有镜头共用一份 rendered previous。例如主视图 60 Hz、监视器 15 Hz：两者使用同一当前姿态，但应分别相对于自己的上次成功画面计算刚体、骨骼和 Morph 运动。必要的旧姿态可用共享版本引用保留，不能让慢视图读取快视图刚刚覆盖的 previous。历史缺失、对象首次进入视图或不连续跳转时，该视图明确失效相应历史。

## 身份、缓存与扩展

场景使用带生命周期代次的 SceneInstanceId；视图使用独立 ViewId；相机来源身份只描述输入来源。历史至少按 SceneInstanceId + ViewId + 相关配置/设备代次隔离，不能只用 CameraId、TextureId 或 WindowId。切换绑定、重建目标和更改采样配置按影响范围使历史失效；单纯改变输出的展示位置不使历史失效。

资源共享需说明缓存键及依赖。几何/纹理上传和兼容配置的 pipeline 可按资源身份与版本共享；环境预计算也需包含环境参数。CSM、屏幕空间效果、Gaussian 相机排序等不能仅按 SceneId 共用。可变的相机 uniform、骨骼或实例缓冲使用独立区间/版本，或有明确的提交顺序，避免多个视图编码后都读取最后一次覆写的数据。显示同一已渲染输出可以直接共享，无需复制整套视图状态。

渲染扩展区分 scene update/prepare 和 view render。GPU 灯光、粒子等模拟按场景时钟推进，共享当次输出；每个视图分别消费并做必要的剔除/投影。用户 Behavior 不因材质预览、阴影 pass、第二镜头或窗口重绘被额外执行。

输入从 Window → PresentationViewport → 交互控制器路由。控制器可以发出相机或场景编辑命令，渲染视图本身不拥有输入驱动的 Scene 更新。拾取请求记录 ViewId、SceneFrame、目标代次和显示到渲染像素的映射；窗口移动、异步结果过期和场景切换不能把结果应用到错误对象。

## 已落地的运行时边界

| 迁移前的耦合 | 当前接口与实现 |
| --- | --- |
| `Camera` 混合镜头、viewport_size、jitter 和可消费 cut | 新路径读取 `CameraSample`；`CameraViewState` 独立维护 jitter 与已观察 cut epoch。旧 Camera 便捷方法保留兼容，不是新多视图入口的历史所有者 |
| `Engine::resize` / `compose_frame` 修改作者相机尺寸、推进相机 | `Engine::default_view` 持有默认视图；resize 更新输出与输入尺寸，compose 内部使用普通视图路径 |
| 时间域用 scene + camera source 分区 | `ViewInstance` 将 `RenderCamera.camera_id` 设为稳定 ViewId；source ID 单独保留，同源镜头可独立渲染 |
| renderer extraction 按 owner/observer 确认 Scene journal | `Scene::publish_frame` 产生只读借用；最后释放发布 guard 时确认该 CPU frontier，各视图拥有自己的同步 cursor |
| Skeleton / Morph 的 previous 由模拟或主 renderer 更新 | 渲染 previous 属于视图，并在成功 GPU 提交后推进；模拟维护当前求值结果 |
| 相机 previous 在 extraction 时推进 | prepare / commit / abandon 分离，丢弃 composer 不提交视图历史 |
| 离屏视图需要主 renderer 最后提交 | `create_offscreen_view` 创建共享设备的普通离屏 backend，两个普通视图可按任意顺序消费同一个 SceneFrame |
| 窗口区域直接等同于渲染视图 | `ViewOutput` 描述已提交画面；`PresentationViewport` 只负责展示区域与输入映射，不触发场景求值或渲染 |

当前 `SceneFrame` 是同步、零深拷贝的借用发布，不是跨模拟 tick 保留的完整场景快照。发布过程完成必要的 transform / 当前 pose 准备；每个消费者获得同一个只读 Scene 和 mutation batch。guard 释放后，错过变更覆盖范围的视图会安全执行完整同步，不通过保留无限 journal 维持增量路径。CPU frontier 的确认与某视图是否提交 GPU 工作无关。

**共享作者 Scene、当前 pose 与发布 frontier，不等于已经将所有 CPU 渲染事实集中提取一次。** 当前后端仍按视图保留增量 RenderWorld、current-item 派生缓存及逐视图历史；多个 backend 共享 device/queue，但 ResourceManager 和部分 GPU 资源缓存仍独立。集中共享相机无关派生事实和进一步消除重复上传，是明确保留的后端优化方向；不能把这些缓存称为独立场景模拟，也不能宣称已完成集中去重。单视图与多视图的实际代价以[验证记录](render-view-validation.md)中的直接测量为准。

同一 backend 可以串行执行多个持久视图并保留各自历史，但它们默认写同一个物理输出。后一次写入会使旧输出 token 失效；需要两幅画面同时保持可采样时，使用两个保留输出 backend，或显式完成调用方自己的输出保存/合成。`ViewOutput` 不拥有纹理，不能靠复制描述符延长图像寿命。

下面的阶段顺序仍作为目标路线；前两阶段的接口与历史隔离已有实现，集中 CPU 事实共享、更多后端资源共享仍是当前实现与完整目标之间的边界：

实施分阶段进行，先落基础再扩展素材 UI：

1. **相机与视图契约**：建立 CameraSample、ViewId/ViewState 和输出/展示绑定；分离相机可变历史，保留作者相机数据与旧调用便利入口。先覆盖同相机两个不同尺寸/AA 的离屏视图。
2. **场景发布与提交历史**：拆分相机无关同步与逐视图准备，迁移刚体、骨骼、Morph 及相机历史，统一成功提交边界；把画中画迁到两个普通视图。旧适配器在此阶段仍可保留，避免一次性改写全部渲染管线。
3. **素材预览**：独立素材 SceneSession 使用同一 ViewInstance 路径；再接按需刷新、缩略图队列与缓存。普通镜头和独立素材不各建一套渲染 API。
4. **窗口呈现**：接入同窗口分区、跨窗口输出复用和可分离工具窗口；窗口事件不额外驱动模拟。按测量结果优化共享 GPU 缓存，不以新增 crate 代替职责拆分。

首两阶段的必要验收包括：双镜头同一求值结果；同相机双输出尺寸/AA 互不干扰；渲染顺序交换无场景副作用；关闭任意视图其他视图继续工作；快慢视图的刚体/骨骼/Morph previous 正确；失败提交不推进历史；暂停场景后 AA 可继续收敛；一个输出被两个展示区域复用时只渲染一次；项目/场景切换及资源失效不会串状态。多窗口阶段另外验证不同 DPI、隐藏恢复、Surface 失败和独立关闭。
