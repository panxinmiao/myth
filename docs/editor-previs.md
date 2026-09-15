# Myth Editor 镜头预演路线

状态：2026-09-16，P1 与 P2 已实现。本文区分已完成的单镜头能力和后续计划；真实模型交互与用户创作验收继续单独进行。

目标是在同一份可保存的 Myth 场景中完成白模布局、命名相机、动画与镜头预演，再把确定帧范围的画面交给后续视频制作流程。第一步是可靠地导出一个 5 秒、24 FPS 的单镜头；后续再增加摄影语义编辑和共享场景中的多镜头组织。

## 当前基础

Myth 已有可复用的作者数据和运行时边界：

- `SceneDocument` 保存节点、层级、相机、灯光、资产、动画与 Behavior 文档，并提供 `editor_metadata` 扩展区。项目可以登记多份独立场景，场景保存、项目保存和编辑器本地状态已有各自职责。
- 动画编辑器支持作者动画、关键帧、预览和运行时同步。动画 action 属于 player，引用不能只靠一个可能重名的 action 名称定位。
- Scene assistant 使用结构化查询和编辑工具，能够准备对象布局、材质、灯光、相机及 TRS 动画的候选修改。候选通过文档与版本校验后，由用户在编辑器应用为一次 Undo；模型没有另一份持久场景。
- 引擎具有 headless 初始化、离屏渲染与像素读取基础，`examples/headless_export.rs` 展示单帧图像导出。该示例不是镜头视频导出功能，也不定义预演的动画采样规则。

P1 在这些基础上增加 Shot dock、离屏取帧/视频输出，以及基础白模和 Shot 的 Agent 作者操作。摄影语义反求、Agent 导出、多镜头剪辑、连续 Shot 预览和视频生成服务调用仍不属于 P1。

相关说明：[场景助手](editor-agent.md)、[项目目录](editor-projects.md)、[场景持久化](architecture/scene-persistence.md)。基础实现入口：[`SceneDocument`](../crates/myth_scene_io/src/document.rs)、[动画文档](../crates/myth_scene_io/src/animation.rs)、[作者编辑接口](../demo_apps/editor/src/authoring/mod.rs)、[headless 示例](../examples/headless_export.rs)。

## 单一作者文档

Shot 是 `SceneDocument.editor_metadata["myth.editor.previs.v1"]` 中有版本的作者数据，内容为 `{ "version": 1, "shots": [...] }`。它引用同一场景内的相机节点与动画 action，不复制节点、材质、动画轨道或另一份完整场景。GUI、Agent Shot 作者操作、保存和导出都通过同一模型读取与验证这些引用。

| 数据 | 职责 |
| --- | --- |
| `id`、`name` | 标识镜头；改名不改变身份。 |
| `camera` | 指定场景内的相机节点 ID；节点名称用于显示，稳定引用用于解析。 |
| `actions` | `[{ "player": "节点 ID", "action": "该 player 中的 action key" }]`；显式列出本镜头参与采样的 action。空列表表示静态镜头。 |
| `start_frame`、`end_frame` | 整数帧区间，统一为左闭右开 `[start_frame, end_frame)`。 |
| `fps` | 该镜头的固定采样帧率，与墙上时钟和 GUI 刷新率无关。 |
| `width`、`height` | 预览帧与视频导出的输出尺寸；相机画幅按该输出计算。 |

默认 Shot 为 `[0, 120)`、24 FPS、1280 × 720。模型限制每场景最多 64 个 Shot，每个 Shot 最多 16 个 action、每个 player 最多选择一个 action；不同 action 不能写入同一节点的同一动画属性。FPS 范围为 1–120，帧数量最多 36000，绝对 `end_frame` 不超过 1000000，以保留 `f32` 采样时间的逐帧分辨率；尺寸每边为 64–4096，像素总数不超过 4096 × 2160。MP4 输出还要求宽高均为偶数。

镜头 UI 的选中项、正在查看的帧、进度、预览纹理和任务取消状态是临时工作区状态，不形成第二份 Shot 真相。预览或导出开始后使用该次请求的文档快照；后续编辑不能悄悄改变已开始任务的输入。

镜头引用暂时失效时，保留 Shot 文档与原引用，以便修复。**缺失相机、相机引用指向非相机节点、缺失 player/action 或其他无法解析的引用必须阻止预览与导出**，并指出具体引用。禁止静默改用编辑器相机、任意同名对象或剩余 action，让看似成功的文件偏离作者意图。保留可修复数据与允许执行是两种不同状态。

Shot 编辑沿用文档编辑、修改标记和 Undo 规则；保存后重开仍从同一 metadata 读取。未来版本的 metadata 不应被旧版本默认值覆盖。

## P1：单镜头与固定 120 帧视频（已实现）

### 用户流程与范围

1. 在场景中准备命名相机，以及需要的相机或对象动画 action。已有动画工具和 Scene assistant 可以帮助准备这些场景内容。
2. 在 GUI 的 **Shot dock** 创建或选择镜头，指定 camera/actions 引用、起止帧、FPS 和尺寸；也可以让 Agent 准备 Shot 候选并应用。首个验收镜头使用 `[0, 120)`、24 FPS，即 5 秒。
3. 使用 **Preview frame** 请求指定帧。渲染图像显示在独立 **Shot Preview** 窗口中，不切换作者运行时的活动相机，也不把采样姿态写回作者场景。
4. 使用 **Export** 选择一个尚不存在的输出目录，后台按固定帧范围渲染并编码，成功后发布含 MP4 与清单的完整目录。界面显示阶段、已完成帧数和取消入口，任务结束后报告结果或具体错误。

P1 的 Preview frame 是离散帧检查，不是连续视频播放。Shot Preview 与 Export 共用同一离屏渲染路径、命名相机、资源加载和动画采样规则，因此指定帧与视频对应帧具有相同的场景含义。单帧预览不是作者视口截图。

首版不包括多镜头剪辑、镜头顺序拼接、连续 Shot 预览、办公场景一键生成、摄影语义反求或调用外部 AI 视频服务。模型可以准备白模、相机、动画和基础 Shot 数据；Shot 的离屏 Preview frame 与 Export 仍由 GUI 发起，不向 Agent 提供渲染或导出操作。

### 基础 Agent 作者操作

以下名称是 `prepare_scene_edit` 批次中的结构化操作，沿用现有候选预览、版本校验、显式 Apply 和整批一次 Undo，不是模型直接修改文件的入口：

| 操作/查询 | P1 范围 |
| --- | --- |
| `create_proxy` | 创建 `person`、`door`、`desk` 或 `chair` 静态占位模型，指定名称与米制位置。返回的 alias 指向一个命名根节点，子部件为可编辑原生图元；不生成骨骼、步态或外部资产文件。 |
| `create_shot` | 使用相机与 action 引用、名称、帧范围、FPS 和尺寸创建 Shot。alias 指向 Shot 身份，不是场景节点。相机/player 可以引用批次中更早创建的节点 alias。 |
| `update_shot` | 完整替换目标 Shot 的参数并保留 ID；它不是省略字段即保留的局部 patch。新引用必须可解析，可用于修复旧引用；不修改镜头所引用的相机参数或动画曲线。 |
| `delete_shot` | 删除一个 Shot 的 metadata，包括引用失效的 Shot；保留场景相机、action、曲线和白模资产。 |
| `query_scene(kind="shots")` | 返回稳定 ID 的有界 Shot 摘要和 `reference_diagnostics`，引用有效时诊断为空；支持 `ids`、`search`、`after_id`，默认每页 25 项、上限 100 项。损坏或未知版本 metadata 返回错误，不能被默认值覆盖。 |

这些操作与 GUI 复用 Shot/proxy 模型。创建与修改会验证完整候选，失败批次不改变活动场景；删除被引用的相机可以保留待修复 Shot，其预览/导出仍被引用诊断阻止。查询诊断只说明结构与引用状态，不能证明构图、遮挡或画面质量正确。

本轮新增 Agent 能力的验收范围是确定性工具回放，尚未进行接入真实模型服务的端到端验收。摄影语义、自动构图和 Agent 导出继续留待后续。接口以[作者工具 schema](../demo_apps/editor/src/authoring/schema.rs)与[查询实现](../demo_apps/editor/src/authoring/query.rs)为准。

### 时间与动画采样

固定采样的基本关系是：

```text
frame_count = end_frame - start_frame
duration_seconds = frame_count / fps
scene_time(frame) = frame / fps
output_time(index) = index / fps
frame = start_frame + index,  0 <= index < frame_count
```

`[0, 120)`、24 FPS 产生帧号 0 到 119，共 120 帧；第 119 帧在场景时间 `119 / 24` 秒采样，最后一帧的显示时长使输出总长达到 5 秒。不得额外导出第 120 帧。非零起始帧继续引用场景时间，输出视频的第一帧时间戳从零开始。

每个请求建立独立 headless `Engine`，在隔离场景中解析 Shot 的相机和 action 引用。采样时间由帧号计算，不以实时播放增量、UI 帧率或编码耗时推进。P1 沿用动画检查器的显式采样规则：每个已选 action 在 `min(frame / fps, clip_duration)` 求值，越过片段末端保持末帧；采样临时使用完整权重和正常速度，不继承作者播放会话的 enabled、paused、start_time、time_scale、weight 或循环状态。未列入 Shot 的 action 不混入输出，空 action 列表保留作者姿态。原有 action 文档参数保持不变。

预演仅求值受支持的声明式动画与渲染内容，**不执行 Behavior / SceneLogic 生命周期、项目 Rust 代码或动画事件的用户回调**。隔离加载沿用编辑器已注册的内置 codec，未知 Behavior 作为数据保留；渲染只刷新派生变换、骨骼和 Morph，不调用推进行为的 `Engine.update`。依赖脚本、物理或外部状态产生的动作，应在后续明确定义的烘焙流程中转换为可采样数据；P1 不声称复现完整运行中的应用。

P1 保留 Shot 所引用相机的 AA 模式。每个输出帧先标记 camera cut，清除上一输出帧的相机历史；TAA 在同一作者时刻做 8 次固定子采样，非 TAA 只渲染 1 次，最后读取一次 RGBA。子采样的时间不前进，`delta_time` 为零。单帧预览与视频使用相同策略，使离散取帧不依赖先前拖动时间游标的顺序。

独立引擎与明确时间避免污染作者场景，但本身不保证所有 GPU 输出跨机器、驱动或引擎版本逐字节相同。时间相关后处理、随机采样、历史缓存与资源就绪策略需要按固定输入验证。P1 首先保证精确帧地址、帧数量与相机/动画一致性，不承诺编码后 MP4 文件的字节一致。

### 编码与任务生命周期

视频编码使用本机 **FFmpeg**，通过 `PATH` 调用 `ffmpeg`，并用同一安装中的 `ffprobe` 核验结果，不把这些二进制或 CozyClay 编码代码随编辑器分发。本次开发机器已在 `D:/ffmpeg/bin` 安装工具；编辑器进程仍需要能从自己的 `PATH` 找到它们。编码器需要 `libx264` 支持，接收 raw RGBA 管道，输出 H.264 / yuv420p MP4。RGB 到 YUV 转换显式采用 BT.709 矩阵和 limited range；输出标注 BT.709 色域/矩阵、sRGB transfer（`iec61966-2-1`）及 limited range（`tv`）。缺失工具、缺少所需编码器或参数不受支持时必须显示可操作错误，不报告导出成功。

渲染与编码在后台任务中完成。任务拥有独立引擎、子进程和临时输出，GUI 负责展示进度及发送取消。新请求不得与旧任务争用同一预览结果或输出路径；过期任务返回的图像不能覆盖用户后来选择的 Shot 预览。

导出先在目标目录旁创建本次任务拥有的 `.myth-previs-<uuid>` 临时目录，仅在所有帧完成、像素读取成功、编码器成功退出、`ffprobe` 核验尺寸/帧数/FPS 且清单写入成功后，才将该目录重命名为目标。目标已存在时拒绝导出，首版不覆盖既有目录。失败或取消不能把半个文件呈现为成功结果。

成功目录包含：

```text
<输出目录>/
  preview.mp4
  manifest.json
  probe.json
  encoder.log
```

`manifest.json` 包含 `version`、完整 `shot`、`frames`、`render_policy`、`source_document_sha256`、`frame_rgba_sha256` 与 `warnings`。源文档哈希针对该请求的序列化 `SceneDocument`，不包含外部资产文件的内容；逐帧哈希针对编码前 RGBA。视频采用 YUV 色度采样和有损压缩，不保证解码像素等于 RGBA，也不能用这些哈希直接验证解码像素。`probe.json` 保存媒体核验结果，`encoder.log` 保存编码诊断。Behavior 未运行等限制写入警告；清单不是对脚本效果已经烘焙的证明，也不等于外部资产文件内容的完整快照。

取消是协作式的，需覆盖初始化、资源加载、逐帧渲染/读取、向编码器写入和最终等待阶段。任务必须终止并回收自己的编码子进程、关闭管道并处理临时输出；资源释放结束后才进入可重试状态。管道错误、编码器提前退出、GPU 初始化/读取失败和发布失败都需要保留真实原因，不用“完成”掩盖部分结果。

### P1 验收清单

以下能力已通过领域测试、真实 GPU／FFmpeg 导出及界面 smoke 验证；文件选择对话框和真实模型创作仍需桌面交互验收：

- 保存并重开场景后，Shot 的稳定身份、引用、帧范围、FPS 与尺寸保持一致；Undo 能恢复镜头修改。
- 缺失引用保留为可修复数据，但 Preview frame 和 Export 被阻止且定位具体问题。
- `[0, 120)`、24 FPS 导出可解码 MP4，120 帧、5 秒、约定尺寸，首末帧为 0 与 119；非零起始范围也遵守同一契约。
- Preview frame 与 Export 共用离屏路径；输出使用命名相机且没有编辑器 gizmo、选框或其他工作区覆盖层。
- 预览与导出不切换作者活动相机，不改变作者节点姿态、动画播放状态、文档版本或 Undo；不执行 Behavior。
- 导出期间可以看到进度并请求取消；失败和取消后没有孤立编码器、误发布文件或被永久占用的导出状态。
- 静态单镜头不依赖动画存在；已有相机和对象 action 的受支持动画可共同采样，未选择 action 不混入。
- Agent 能以同一作者批次创建白模和 Shot、查询与修复引用、删除 Shot，应用为一次 Undo；不自动应用、保存、渲染或导出。

### 本机 smoke-test 入口

在仓库根目录执行以下命令之一。该入口会使用真实 GPU 与本机 FFmpeg/ffprobe，不调用模型服务。

```powershell
cargo run -p myth_editor -- --previs-smoke-test
```

已构建 release 可执行文件时，也可以运行：

```powershell
./target/release/myth_editor.exe --previs-smoke-test
```

每次运行创建独立的 `target/previs-smoke/<uuid>/`，成功产物包括：

```text
target/previs-smoke/<uuid>/
  before-save/             # 第一次导出，120 帧
  after-reopen/            # 保存并重开场景后再次导出，120 帧
  taa/                     # 非零起始帧 [10,13)，3 帧 TAA 对照
  product.mythscene
  product.mythscene.assets/ # 保存流程按需生成
  frame-000.png
  frame-060.png
  frame-119.png
```

两个导出子目录各含 `preview.mp4`、`manifest.json`、`probe.json` 与 `encoder.log`。入口检查同机重复导出的逐帧 RGBA 哈希、首/中/末单帧与视频采样一致性、准确相机姿态、保存重开、作者数据保持、取消清理及拒绝覆盖已有输出。取消测试的目录不应发布，临时 staging 也不应残留。失败时报告具体阶段，不替代 GUI 操作或真实模型链路的验收。实现见 [`previs/smoke.rs`](../demo_apps/editor/src/previs/smoke.rs)。

本机记录：289 个单元测试通过、2 个既有外部条件测试忽略；`agent_authoring` 与 `previs_authoring` 各 5 个集成测试通过；严格 Clippy 通过。真实导出核验 1280×720、24 FPS、120 帧，保存重开前后逐帧 RGBA 相同；静态镜头、非零起始帧 TAA 的单帧／视频对照及逆向取帧均通过。23 个界面 GPU smoke 场景通过，含 Previs 表单及预览浮窗；浮窗布局测试使用已捕获场景图像，镜头渲染正确性由独立导出 smoke 核验。未使用真实模型服务完成新的 Shot 创作回合，因此这些记录不表示自然语言任务成功率已经验收。

## P2：办公白模与摄影构图（已实现；M2）

白模目录扩展为 24 种，按人物、建筑、家具和道具分类，可搜索并查看米制尺寸。Content Browser、Window 和 Previs 都能打开同一个 Greybox library；Assistant 通过 `list_greybox_library` 发现同一目录，再由 `create_proxy` 创建普通可编辑节点。来源信息保存在第三方许可文档中，创作界面使用编辑器自身的功能名称。

新增 `frame_subject` 和 `describe_shot`。前者用真实基础几何及层级变换为透视相机构图，仅改变相机作者姿态；GUI 与 Agent 共用求解器。后者投影加载后实际包围盒，标明作者／动画观察姿态及裁剪范围，不将视锥包含误报为无遮挡可见。自动构图首版拒绝外部／变形几何及正交相机，镜头预览和人工相机编辑仍可使用这些内容。

局部请求可添加严格 `scope`，明确允许改变的已有节点和动画 clip。全部操作和 rest pose 规范化后检查最终候选，越界整批拒绝；批准候选后仍是一次 Undo。它保护作者记录，不保证获准父节点的移动不会影响子节点世界位置。

办公验收使用 8 秒、24 FPS 镜头：人物根节点 0–5 秒移到桌边，相机仅 6–8 秒推进。`--office-smoke-test` 核验 192 帧导出、精确姿态和保存重开；作者接口测试覆盖仅修改相机、桌子移动后更新人物终点及撤销。人物没有步态或骨骼表演。真实模型自然语言成功率与固定工具回放分开验收。

完整使用方法、范围约束和边界见[白模库与摄影构图](editor-greybox-photography.md)。多镜头剪辑、自动运镜意图分解、Agent 导出任务与结果契约仍属后续能力。

### 编辑时取景与相机监视器

主视口处于 `Editor camera` 时，直接在 Gizmo 以外左键拖动即可环绕观察；短点击仍用于选择，`Alt` + 左键也可显式环绕。中键／右键平移，滚轮缩放。相机与灯光辅助图标用于定位和选择组件，选中后显示视锥或灯光方向／范围参考；在视口右上相机菜单中分别控制 `Cameras`、`Lights` 和 `Grid`。

**Camera monitor** 在编辑视口内持续显示活动场景相机或手动指定镜头。工作时可保持主视口自由移动，调整节点姿态、灯光和相机，再在监视器中检查构图。监视器观察当前场景／动画采样姿态，不改变活动相机或记录关键帧；它按镜头宽高比显示，并采用该相机的 AA 与场景渲染设置。监视器不会额外推进动画或执行 SceneLogic。

监视器右上的 `×` 隐藏面板，视口相机菜单中的 `Camera monitor` 恢复。Play、材质预览、主视口场景镜头模式以及过小视口会暂时隐藏它。监视器及其菜单接管鼠标输入，操作面板不会穿透成主视口的导航或选择。

选中场景相机后，可以开启 `Camera motion path` 并通过 `Selected camera path` 选择一个相关 action；只有一个相关 action 时自动选中。浅蓝路径包含相机及父节点的 TRS，绿色／橙色标记起点／终点，Step 跳变保留断点。路径按引擎插值规则在 clip 时间上采样，最多 257 个路径点和 128 个关键帧标记；它是所选动作完整权重的独立观察，不执行 SceneLogic、不混合其它动作，也不套用启动速度或循环。显示路径不改变当前姿态或作者数据。

监视器与 Shot 的 `Preview frame` 用途不同：监视器随当前编辑状态实时更新；确定导出某个 Shot 的帧、显式 actions 和输出参数时，仍使用 `Preview frame` 与 Export。监视器本身不启动 Shot actions，也不提供多镜头剪辑播放。

监视器在同一 GPU 上维护额外视图，会增加渲染耗时和显存使用；不需要同时观察镜头时可关闭。

## P3：共享场景中的多镜头（计划）

多个 Shot 引用同一 `SceneDocument` 中的节点、资产和动画。修改共享场景后，可以明确判断哪些镜头受到影响；复制 Shot 不复制完整场景。每个镜头仍有独立相机、动作选择、帧范围与输出参数。

P3 再定义镜头排序、片段拼接、连续预览和整段导出。场景时间与剪辑输出时间需要分开表示；镜头之间的空档、重叠、转场及不同 FPS 的处理必须成为文档契约，不能隐含在 GUI 播放状态中。多镜头导出固定一份场景版本及资源快照，避免不同镜头读取到不同修订。

这里的“共享场景”首先表示多个镜头复用同一作者场景，**不表示已经实现多人实时协作服务**。若以后引入多人编辑，再单独设计操作 ID、版本前置条件、日志重放、重连和条件 Undo；这些不属于 P1，也不是现有多场景项目列表自动提供的能力。

## CozyClay 参考审计与许可边界

官方仓库：[NomaDamas/CozyClay](https://github.com/NomaDamas/CozyClay)。本次只读审计固定于提交 [`e66ef06c0fbe56e913528c995cb1d67beb2d679d`](https://github.com/NomaDamas/CozyClay/commit/e66ef06c0fbe56e913528c995cb1d67beb2d679d)，提交时间为 2026-09-15 18:32:57 UTC。以下链接均固定到该提交，避免把后续 main 分支变化混入结论。

| 参考范围 | 该版本中核实的内容 | Myth 的独立实现方向 |
| --- | --- | --- |
| [Shot 模型](https://github.com/NomaDamas/CozyClay/blob/e66ef06c0fbe56e913528c995cb1d67beb2d679d/src/cuts.js)与[持久化](https://github.com/NomaDamas/CozyClay/blob/e66ef06c0fbe56e913528c995cb1d67beb2d679d/src/shot-authoring.js) | 稳定镜头 ID、相机关键帧及镜头相机块；旧 20 FPS 数据迁移至 24 FPS 时保持时长。 | 使用 Myth 节点/action 引用；明确定义 metadata 版本、时间单位和迁移。 |
| [摄影语义](https://github.com/NomaDamas/CozyClay/blob/e66ef06c0fbe56e913528c995cb1d67beb2d679d/src/shot.js)与[MCP 实现](https://github.com/NomaDamas/CozyClay/blob/e66ef06c0fbe56e913528c995cb1d67beb2d679d/mcp/tool-handlers.mjs) | 从几何描述景别与视角；按意图反求构图，并设置实际镜头朝向。 | 复用 Myth 几何与相机数学；以真实主体包围范围和投影校验语义。 |
| [Live 协议](https://github.com/NomaDamas/CozyClay/blob/e66ef06c0fbe56e913528c995cb1d67beb2d679d/mcp/LIVE-PROTOCOL.md) | live 编辑器接管读写；操作进入 UI 状态和 Undo。批处理仅覆盖物体，默认非原子，原子失败回滚；不能视为全场景跨类型事务。 | 基础 Shot 作者操作复用 Myth 已有候选文档与 Undo；明确事务结果和适用范围。 |
| [固定帧导出](https://github.com/NomaDamas/CozyClay/blob/e66ef06c0fbe56e913528c995cb1d67beb2d679d/src/offscreen-export.js)与[采样边界](https://github.com/NomaDamas/CozyClay/blob/e66ef06c0fbe56e913528c995cb1d67beb2d679d/src/sample-at.js) | 按绝对帧读取像素并编码；像素确定性与压缩视频字节一致性分开。 | 独立 headless Engine 和本机 FFmpeg；固定输入时间、尺寸及准确帧数。 |
| [项目/导出契约文档](https://github.com/NomaDamas/CozyClay/blob/e66ef06c0fbe56e913528c995cb1d67beb2d679d/docs/project-authoring-export-contract.md) | 文档明确是 proposal，包含 snapshot、操作日志、多人条件 Undo 等设想。 | 仅作后续研究，不能列为 CozyClay 或 Myth 已实现能力。 |

CozyClay 的帧结束边界是 inclusive；**Myth 本文与 P1 统一采用 exclusive `end_frame`**。同一个 120 帧镜头在两者中的区间分别是 `[0, 119]` 和 `[0, 120)`，不能直接复用端点值。

[官方许可说明](https://github.com/NomaDamas/CozyClay/blob/e66ef06c0fbe56e913528c995cb1d67beb2d679d/LICENSING.md)将 CozyClay 组合项目声明为 **AGPL-3.0-or-later**，完整文本见 [LICENSE](https://github.com/NomaDamas/CozyClay/blob/e66ef06c0fbe56e913528c995cb1d67beb2d679d/LICENSE)。2026-08-21 以前的贡献保留 GPL-3.0-or-later 条款，第三方依赖、字体、模型和权重另有许可。修改版通过网络供用户交互时的源码提供要求由该说明明确列出。

本路线采用设计参考和独立实现：不将 CozyClay 的 AGPL/GPL 源码、提示词模板、网页文案、素材或测试样本复制进 Myth，也不把更换语言当作规避许可的方式。需要实际引入第三方实现或资产时，另行确认其具体许可与分发方式。FFmpeg 在 P1 中是用户本机安装、通过 PATH 调用的外部工具；这不构成对未来捆绑分发方案的许可结论。

P1 的四种及 P2 扩展后的 24 种静态白模另有独立来源：它们改编自 **Sam Wasserman（wassermanproductions.com）** 的 Blockout 程序化尺寸与组合，固定提交 `3f2d0564fd575f70fc28e9bfaa7e94b05e3955d9`，许可为 Apache-2.0。Myth 版本使用原生图元和共享资产，保留相应版权、LICENSE、NOTICE 与修改说明；这一来源与 CozyClay 的设计参考分开记录。详见[Blockout 来源与改编说明](../demo_apps/editor/third_party/blockout/README.md)。
