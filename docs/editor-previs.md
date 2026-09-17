# 镜头预演与视频导出

在同一份可保存的 Myth 场景中制作白模布局、命名相机和动画，再以固定帧范围导出单镜头视频。默认镜头为 5 秒、24 FPS、1280 × 720。

## 创建、预览和导出镜头

1. 在场景中准备命名相机，以及需要的相机或对象动画 action。已有动画工具和 Scene assistant 可以帮助准备这些场景内容。
2. 打开底部 **Previs**（或 **Window → Previs**），创建或选择 Shot，指定 camera、Sequence 或 actions 引用、起止帧、FPS 和尺寸；也可以让 Agent 准备 Shot 候选并应用。默认镜头使用 `[0, 120)`、24 FPS，即 5 秒。
3. 使用 **Preview frame** 请求指定帧。渲染图像显示在独立 **Shot Preview** 窗口中，不切换作者运行时的活动相机，也不把采样姿态写回作者场景。
4. 使用 **Export** 选择一个尚不存在的输出目录，后台按固定帧范围渲染并编码，成功后发布含 MP4 与清单的完整目录。界面显示阶段、已完成帧数和取消入口，任务结束后报告结果或具体错误。

Preview frame 是离散帧检查，不是连续视频播放。Shot Preview 与 Export 共用同一离屏渲染路径、命名相机、资源加载和动画采样规则，因此指定帧与视频对应帧具有相同的场景含义。单帧预览不是作者视口截图。

当前不包括多镜头剪辑、镜头顺序拼接、连续 Shot 预览或调用外部 AI 视频服务。模型可以准备白模、相机、动画和基础 Shot 数据；Shot 的离屏 Preview frame 与 Export 仍由 GUI 发起，不向 Agent 提供渲染或导出操作。

## 镜头数据与保存

Shot 是 `SceneDocument.editor_metadata["myth.editor.previs.v1"]` 中有版本的作者数据，内容为 `{ "version": 1, "shots": [...] }`。它引用同一场景内的相机节点与动画 action，不复制节点、材质、动画轨道或另一份完整场景。GUI、Agent Shot 作者操作、保存和导出都通过同一模型读取与验证这些引用。

| 数据 | 职责 |
| --- | --- |
| `id`、`name` | 标识镜头；改名不改变身份。 |
| `camera` | 指定场景内的相机节点 ID；节点名称用于显示，稳定引用用于解析。 |
| `sequence` | 可选场景序列 ID；选择后按场景时间编排动作，并要求 actions 为空。 |
| `actions` | `[{ "player": "节点 ID", "action": "该 player 中的 action key" }]`；未选 Sequence 时显式列出试听 action。两者都为空表示静态镜头。 |
| `start_frame`、`end_frame` | 整数帧区间，统一为左闭右开 `[start_frame, end_frame)`。 |
| `fps` | 该镜头的固定采样帧率，与墙上时钟和 GUI 刷新率无关。 |
| `width`、`height` | 预览帧与视频导出的输出尺寸；相机画幅按该输出计算。 |

默认 Shot 为 `[0, 120)`、24 FPS、1280 × 720。每场景最多 64 个 Shot，每个 Shot 最多选择 16 个不重复的 action。同一 player 下可以同时选择多个动作，例如角色的骨骼动作与外层节点路线；不同 action 不能写入同一节点的同一动画属性。FPS 范围为 1–120，帧数量最多 36000，绝对 `end_frame` 不超过 1000000，以保留 `f32` 采样时间的逐帧分辨率；尺寸每边为 64–4096，像素总数不超过 4096 × 2160。MP4 输出还要求宽高均为偶数。

镜头 UI 的选中项、正在查看的帧、进度、预览纹理和任务取消状态是临时工作区状态，不形成第二份 Shot 真相。预览或导出开始后使用该次请求的文档快照；后续编辑不能悄悄改变已开始任务的输入。

镜头引用暂时失效时，保留 Shot 文档与原引用，以便修复。**缺失相机、相机引用指向非相机节点、缺失 player/action 或其他无法解析的引用必须阻止预览与导出**，并指出具体引用。禁止静默改用编辑器相机、任意同名对象或剩余 action，让看似成功的文件偏离作者意图。保留可修复数据与允许执行是两种不同状态。

Shot 编辑沿用文档编辑、修改标记和 Undo 规则；保存后重开仍从同一 metadata 读取。无法识别的 metadata 版本会保留原数据，并阻止不兼容的编辑。

## 时间与动画采样

固定采样的基本关系是：

```text
frame_count = end_frame - start_frame
duration_seconds = frame_count / fps
scene_time(frame) = frame / fps
output_time(index) = index / fps
frame = start_frame + index,  0 <= index < frame_count
```

`[0, 120)`、24 FPS 产生帧号 0 到 119，共 120 帧；第 119 帧在场景时间 `119 / 24` 秒采样，最后一帧的显示时长使输出总长达到 5 秒。不得额外导出第 120 帧。非零起始帧继续引用场景时间，输出视频的第一帧时间戳从零开始。

每个请求建立独立 headless `Engine`，在隔离场景中解析 Shot 的相机和动画引用。采样时间由帧号计算，不以实时播放增量、UI 帧率或编码耗时推进。

选中 **Sequence** 时，按 `frame / fps` 对场景序列求值，遵循各片段的排期、裁剪、速度、循环和交叉过渡。这与场景播放对序列控制属性的规则一致。超出总时长的取帧保持序列末态；即使序列配置循环，显式取帧仍定位到末端，循环只用于实时推进。编排说明见[场景动画编排](editor-sequences.md)。

未选 Sequence 时，继续使用动画检查器的片段试听规则：每个已选 action 在 `min(frame / fps, clip_duration)` 求值，越过片段末端保持末帧；采样临时使用完整权重和正常速度，不继承作者播放会话的 enabled、paused、start_time、time_scale、weight 或循环状态。未列入 Shot 的 action 不混入输出；Sequence 和 actions 都为空时保留作者姿态。原有 action 文档参数保持不变。

预演仅求值受支持的声明式动画与渲染内容，**不执行 Behavior / SceneLogic 生命周期、项目 Rust 代码或动画事件的用户回调**。隔离加载沿用编辑器已注册的内置 codec，未知 Behavior 作为数据保留；渲染只刷新派生变换、骨骼和 Morph，不调用推进行为的 `Engine.update`。依赖脚本、物理或外部状态产生的动作，应在后续明确定义的烘焙流程中转换为可采样数据；预演不复现完整运行中的应用。

预演保留 Shot 所引用相机的 AA 模式。每个输出帧先标记 camera cut，清除上一输出帧的相机历史；TAA 在同一作者时刻做 8 次固定子采样，非 TAA 只渲染 1 次，最后读取一次 RGBA。子采样的时间不前进，`delta_time` 为零。单帧预览与视频使用相同策略，使离散取帧不依赖先前拖动时间游标的顺序。

独立引擎与明确时间避免污染作者场景，但本身不保证所有 GPU 输出跨机器、驱动或引擎版本逐字节相同。时间相关后处理、随机采样、历史缓存与资源就绪策略需要按固定输入验证。预演保证精确帧地址、帧数量与相机/动画一致性，不承诺编码后 MP4 文件的字节一致。

## 视频编码与导出结果

视频编码使用本机 **FFmpeg**，通过 `PATH` 调用 `ffmpeg`，并用同一安装中的 `ffprobe` 核验结果。编辑器进程需要能从自己的 `PATH` 找到这两个工具。编码器需要 `libx264` 支持，接收 raw RGBA 管道，输出 H.264 / yuv420p MP4。RGB 到 YUV 转换显式采用 BT.709 矩阵和 limited range；输出标注 BT.709 色域/矩阵、sRGB transfer（`iec61966-2-1`）及 limited range（`tv`）。缺失工具、缺少所需编码器或参数不受支持时必须显示可操作错误，不报告导出成功。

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

## 白模与摄影构图

底部 **Asset Library** 提供 24 种人物、建筑、家具和道具白模。选择卡片在 **Asset Inspector** 中查看预览，再使用 **Add to scene** 或拖入场景视口创建实例。项目导入的模型、Gaussian 和材质位于 **Project Resources → Assets**。GUI 与 Assistant 使用同一份白模目录；基础几何可以通过 `frame_subject` 构图，用 `describe_shot` 检查投影。局部编辑可用 `scope` 限定允许改变的节点和动画。

使用方法和支持范围见[白模库与摄影构图](editor-greybox-photography.md)。Assistant 可以准备白模、相机、动画和 Shot 候选；离屏预览与视频导出仍由 GUI 发起。

## 编辑时取景与相机监视器

主视口处于 `Editor camera` 时，直接在 Gizmo 以外左键拖动即可环绕观察；短点击仍用于选择，`Alt` + 左键也可显式环绕。中键／右键平移，滚轮缩放。相机与灯光辅助图标用于定位和选择组件，选中后显示视锥或灯光方向／范围参考；在视口右上相机菜单中分别控制 `Cameras`、`Lights` 和 `Grid`。

**Camera monitor** 在编辑视口内持续显示活动场景相机或手动指定镜头。工作时可保持主视口自由移动，调整节点姿态、灯光和相机，再在监视器中检查构图。监视器观察当前场景／动画采样姿态，不改变活动相机或记录关键帧；它按镜头宽高比显示，并采用该相机的 AA 与场景渲染设置。监视器不会额外推进动画或执行 SceneLogic。

监视器右上的 `×` 隐藏面板，视口相机菜单中的 `Camera monitor` 恢复。Play、材质预览、主视口场景镜头模式以及过小视口会暂时隐藏它。监视器及其菜单接管鼠标输入，操作面板不会穿透成主视口的导航或选择。

选中场景相机后，可以开启 `Camera motion path` 并通过 `Selected camera path` 选择一个相关 action；只有一个相关 action 时自动选中。浅蓝路径包含相机及父节点的 TRS，绿色／橙色标记起点／终点，Step 跳变保留断点。路径按引擎插值规则在 clip 时间上采样，最多 257 个路径点和 128 个关键帧标记；它是所选动作完整权重的独立观察，不执行 SceneLogic、不混合其它动作，也不套用启动速度或循环。显示路径不改变当前姿态或作者数据。

监视器与 Shot 的 `Preview frame` 用途不同：监视器随当前编辑状态实时更新；确定导出某个 Shot 的帧、显式 actions 和输出参数时，仍使用 `Preview frame` 与 Export。监视器本身不启动 Shot actions，也不提供多镜头剪辑播放。

监视器在同一 GPU 上维护额外视图，会增加渲染耗时和显存使用；不需要同时观察镜头时可关闭。

## 相关文档

- [场景助手](editor-agent.md)
- [项目目录](editor-projects.md)
- [场景持久化](zh/architecture/scene-persistence.md)
- [白模来源与许可](https://github.com/panxinmiao/myth/blob/main/demo_apps/editor/third_party/blockout/README.md)
