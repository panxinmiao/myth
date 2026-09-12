# Myth Editor

Myth Editor 是位于 `demo_apps/editor` 的独立桌面应用，与引擎共享 Cargo workspace。它使用引擎的公开接口和 `myth_scene_io`，为场景创建、属性编辑、预览及保存提供最小工作闭环。初期留在仓库内便于同步验证引擎变化；应用内部按编辑会话、界面、视口和运行时适配分层，后续可以整体迁移为独立项目。

当前已推进到 M3b1：在动画、关键帧、材质和 SceneLogic 编辑基础上，加入项目资源浏览、依赖诊断、资源路径修复与自动恢复快照。应用面向原生桌面运行，界面使用英文，避免依赖系统中文字体。后续制作工具和项目管理的范围见[开发阶段](ROADMAP.md)。

## 启动

在仓库根目录执行：

```powershell
cargo run -p myth_editor --release
```

应用会创建一个可直接编辑的示例场景。也可以指定已有的 Myth 场景文件：

```powershell
cargo run -p myth_editor --release -- "D:/my-project/scenes/example.myth-scene.json"
```

首次编译会构建引擎和图形依赖，耗时长于后续启动。

无窗口的 GPU 验证可运行 `cargo run -p myth_editor -- --smoke-test`，它使用实际场景、视口和面板生成 `target/editor-smoke.png`（材质与资源）、`target/editor-animation.png`（动画定位与 SceneLogic）、`target/editor-playback.png`（自动推进）、`target/editor-keyframes.png`（关键帧）和 `target/editor-imported-playback.png`（真实 GLB 骨骼动画播放）。会话及保存流程测试使用 `cargo test -p myth_editor`。

M3b1 还生成 `target/editor-long-names.png`、`target/editor-project-assets.png`、`target/editor-project-dependencies.png` 和 `target/editor-recovery.png`。smoke 的恢复数据只写入 `target/editor-smoke-project`，不进入日常项目的恢复目录。

## 基本工作流

1. 使用 `File > New scene` 新建场景，或通过 `Open scene...` 打开 `.myth-scene.json`。
2. 使用 `Add` 创建空节点、Box、Sphere、Plane、相机或灯光；使用 `Import glTF / GLB...` 导入模型。
3. 在左侧 `Hierarchy` 中选中节点，或在视口中点击可拾取的对象。搜索框按节点名称和 ID 过滤结果。
4. 使用视口 Gizmo 或右侧 `Inspector` 修改对象。`Object`、`Material / Texture` 和 `SceneLogic` 标签分别提供对象属性、资源编辑及场景逻辑。
5. 点击 `Play scene` 按启动配置运行场景，或在动画面板点击 `Play selected` 预览所选动作；点击 `Stop` 返回编辑，最后用 `Save` 或 `Save as...` 保存。

节点属性面板支持名称、可见性和局部位置、旋转、缩放。相机面板提供投影、视场角、裁剪距离等参数，并可指定场景相机。灯光面板提供颜色、强度、阴影开关及对应类型的基础参数。网格面板提供渲染和阴影开关；内置材质面板提供基础颜色，以及 Physical 材质的粗糙度、金属度等参数。

底部包含 `Content Browser`、`Project`、`Animation` 和 `Log`。Content Browser 是**当前场景的资源列表**，支持卡片/列表切换及名称、类型、来源过滤；点击材质或纹理可在右侧检查和编辑。卡片显示类型、ID 和材质色块，尚不是渲染缩略图。Project 浏览磁盘文件、场景依赖和恢复快照。日志记录编辑器操作与错误，不接管引擎的完整日志输出。

动画、轨道、节点和资源引用的名称默认最多显示 32 个字符，长名保留首尾并以 `…` 省略中间；较窄的控件还会按宽度截断。悬停查看完整名称及 ID。实际名称、搜索内容、动画绑定和保存数据保持完整；名称输入框仍编辑完整内容。路径列使用稍长的显示预算，避免挤压其他操作。

## 项目资源与恢复（M3b1）

`File > Choose project folder...` 或 Project 面板的 `Choose folder...` 选择项目目录。启动时默认为工作目录；随后新建场景以所选项目作为资源基目录，已打开场景保持自己的资源解析基目录。项目选择目前不跨应用启动持久化。

**Files** 按相对路径列出模型、图片、环境贴图、场景及 Shader 等文件，可搜索并直接打开场景或导入支持的模型/图片。Shader、原生侧车文件等类型当前用于浏览。Refresh 重新扫描磁盘；没有后台文件监听或自动重新导入。索引跳过 `.git`、`target`、`node_modules`、`.myth-editor`、符号链接及 Windows junction；默认最多列出 10,000 个资源、检查 50,000 个目录项、深入 32 层，达到限制或遇到访问错误时会提示。

**Dependencies** 按 URI 合并当前场景直接引用的文件，显示 Available、Missing、Inaccessible 或 Remote / unverified，并提供问题过滤。悬停查看完整 URI、解析路径和引用数量。项目之外的本地资源同样有效；本地诊断不下载远程 URI。glTF 内部引用的 `.bin` 和图片由实际加载器检查，当前列表不会递归展开模型内部依赖。

- **Replace path...** 将同一 URI 的全部引用替换为选中的文件，保留资源 ID、材质覆盖值和动画配置。候选场景完整加载成功后才应用，产生一条 Undo 记录；失败保留当前场景和运行时。不会移动或改写外部文件。
- **Reload referenced resources** 重新读取引用文件并重建运行时，保留当前作者文档和撤销历史，适合源纹理、几何内容更新后的检查。它不会把源模型新增/删除的节点、动画轨道或材质结构合并到当前场景。结构不兼容时可能加载失败；自动匹配与覆盖合并属于 M3b2。

**Recovery** 提供 `Snapshot now`、`Automatic snapshots (60 s)` 和历史恢复列表。默认每 60 秒检查一次，仅在未保存的作者文档变化后创建新快照；正在拖动、编辑尚未提交或面板有未 Apply 草稿时会等待。预览期间不触发自动快照，运行时动画、SceneLogic 时钟和编辑相机不参与恢复。

快照位于 `<project>/.myth-editor/recovery/<uuid>/`。每份快照有独立场景文件、所需原生侧车资源及最后发布的 manifest；未完成或损坏的记录不会遮挡其他有效快照。正式场景文件不会被自动保存覆盖。外部模型、图片等仍引用源文件，因此恢复快照不是完整项目资源打包。

启动后的项目扫描会发现已有快照，状态栏 `Recovery (N)` 和 `File > Recovery snapshots...` 均可进入列表。Restore 沿用当前场景的未保存修改处理流程，成功后打开一个**未保存**的恢复场景并保留原正式文件路径；只有之后显式 Save 才更新正式文件。无路径的新场景恢复后仍需要 Save as。

当前保留每次成功快照，不自动删除历史。恢复中的原生资源可能引用快照目录；应先正常保存恢复场景，再清理对应快照。快照历史清理、恢复草稿、源模型结构合并和持久化项目配置属于后续阶段。

## 动画、骨骼与 Morph

1. 导入含动画的 glTF/GLB，打开底部 `Animation`；也可选中普通节点，点击 `Add rotation clip` 创建四秒旋转动作。
2. 选择播放器及动作，点击 **Play selected** 即可自动创建预览并播放。已进入预览时，也可以选择另一个动作再点击此按钮。
3. 使用 Pause、Resume 控制整个预览场景，暂停后可单步推进 `1/60 s`。拖动时间滑块定位当前动作会自动暂停模拟；定位仅计算动画，不执行 SceneLogic。已启用动作可用 Resume 继续；尚未启用的动作使用 Play selected 开始播放。
4. 点击 `Stop` 恢复编辑状态，然后保存。预览时刻、模拟后的变换和逻辑时钟不会写回初始配置。

glTF/GLB 导入会注册全部动画，**动作默认不启用**，由场景作者决定哪些动作自动播放。因此，仅点击顶部 `Play scene` 可能看到静止模型；拖动时间轴仍可以采样禁用动作。Play selected 为这个流程提供显式播放入口，已有场景无需重新导入。

Play selected 只修改隔离预览：启用当前播放器与所选动作，在该播放器内停止其他动作的混合，并将所选权重设为 1。其他播放器继续按原有状态运行，场景逻辑也参与预览。它沿用非零播放速度，零速度临时恢复为 1，保留当前时间；已结束的 Once 动作会按播放方向重新开始。Stop 后全部恢复作者配置。

要让整个场景或保存后重新加载的场景自动播放，在停止预览后打开 `Startup configuration`，启用 `Player enabled` 和所需的 `Action enabled`，关闭 `Start paused`，设置非零播放器/动作速度及合适的权重，点击 **Apply startup settings**，再保存。顶部 Play scene 始终遵循这些启动配置。

播放器支持添加/删除已有 clip 的动作，并显式选择轨道目标节点。`Tracks` 显示目标、插值及关键帧分布，`Clip library` 列出片段。时间显示的三位小数仅是显示精度，不会改写播放游标。

## 关键帧制作（M3a）

顶部 `Keyframes` 打开右侧制作面板，同时显示底部播放面板。两处可分别选择播放器和动作；制作面板编辑片段草稿，底部面板控制隔离的运行时预览。

一个无需外部模型的制作流程：

1. 选中 Box，在 `Keyframes` 中选择 `Translation`，点击 `New clip for selection`。这会创建一秒片段，并在零秒记录当前局部位置。
2. 在 `Insert at` 输入 `1`，点击 `Copy selected value here`，然后在关键帧列表选中一秒的帧，修改 XYZ。
3. 点击 `Apply clip changes`，再点击 Play 查看运动；Stop 返回作者初始位置。最后保存并重开场景。

面板支持 Translation、Rotation、Scale 和 Morph 权重关键帧。可修改选中帧的时间和值，插入、删除、调整片段名称/时长，并选择 Linear 或 Step 插值。时间变化会同步重排对应值；移到已有关键帧时间时，使用移动帧覆盖该时间的旧值。插入相同时间也会替换旧值。不会删除最后一帧，也不会通过缩短时长截掉已有关键帧、事件或动作起始位置；超出末尾的新关键帧会延长片段。

旋转使用 XYZW 四元数并归一化；Morph 系数保持独立且维数固定。组件图显示前四个通道；四元数 Linear 轨道按球面插值显示，Step 显示阶梯。超过 4096 个关键帧的图使用保留极值的概览，并明确标注；这不会减少保存的关键帧。CubicSpline 的值和切线会完整保留，当前只读；切线手柄、图上拖动关键帧及完整曲线工具属于后续子里程碑。

`Record authored pose here` 在指定时间记录目标节点的作者 Transform 或 Morph 默认值。需要记录另一个姿态时，先 Apply 当前草稿，再调整目标对象并回到制作面板记录；它不会把运行时预览姿态当作作者输入，也不会自动连续录制 Gizmo 操作。

多个动作可共享同一片段，修改帧值会影响所有引用。用 `Make clip unique for this action` 创建独立副本后再制作，只影响当前动作。`Track structure` 支持添加/删除轨道并同步其目标绑定；结构修改要求片段已独立，且不能删除最后一条轨道。

片段修改暂存在草稿中，一次 Apply 对应一次 Undo；Revert 放弃草稿。未 Apply 时禁止切换片段、保存或进入预览。动画启动配置与关键帧草稿互斥编辑，避免结构变化丢失另一份草稿。

选中带 Morph 的节点后，可以在动画面板编辑初始权重。各权重是独立的有限系数，不会自动归一化。蒙皮区域显示骨骼、绑定模式、关节及引用节点，可跳转检查；当前不制作骨骼或绘制蒙皮权重。

## 材质、纹理与环境

材质以资源为单位共享。面板显示引用它的网格数量，修改共享材质会影响全部引用对象。`Mesh material` 可更换引用，`Make unique for mesh` 为所选对象创建独立副本，`Duplicate asset` 复制资源。支持新建 Physical、Phong 和 Unlit 材质。glTF 材质编辑写入场景覆盖值，保留来源，不改写源模型。

`Material / Texture` 提供内置材质参数、渲染状态和纹理槽。Physical 包含透明/透射、清漆、Sheen、各向异性、虹彩、SSS、SSR 等扩展；相关功能开关与参数都需要配置。纹理槽支持 UV 通道及变换。修改后点击 **Apply changes** 更新场景，或 **Revert draft** 放弃草稿。高级参数和资源绑定可能触发异步重建，完成后才替换编辑场景。

通过 `File > Import texture...` 或材质面板导入图片，随后将其绑定到材质槽。普通图片默认 sRGB 并生成 mipmap；法线、粗糙度等数据贴图应在纹理检查器中切换为 Linear 后 Apply。同一纹理资源的颜色空间会影响全部引用它的槽；需要不同解释时应使用独立纹理资源。

`File > Import HDR environment...` 同时设置环境贴图与全景背景；材质面板的 `Import HDR` 只导入资源。选中 `Scene settings` 可选择已有环境纹理、强度、旋转和环境光，或切换纯色、渐变、程序化天空、纹理背景。昼夜逻辑影响天空的效果需要程序化背景。

已注册自定义材质可以检查参数及 Shader 合约，当前保持只读。其参数、uniform 字节和 Shader 合约必须由 codec 一致重建，不能把任意 JSON 修改当作有效的着色器编辑；通用编辑 API 属于后续阶段。

## SceneLogic

右侧 `SceneLogic` 支持查看全部场景逻辑，或仅查看引用所选节点的逻辑。SceneLogic 属于场景，引用某个节点不表示它成为该节点的组件。

点击 `+ Day / Night Cycle` 添加内置昼夜循环，编辑初始时刻、累计天数、纬度、速度、太阳/月亮方向光引用与光强，点击 **Apply**，再通过 Play 观察。`Advance clock during Play` 仅控制时钟推进；关闭后逻辑仍会更新绑定光源及程序化天空。太阳/月亮必须引用方向光，不能让多个昼夜角色同时控制同一灯光。

已注册的其他逻辑可通过原始 JSON 编辑参数、状态和声明引用；类型和版本固定。Apply 会先验证数据与 codec，再恢复到隔离运行时；失败保留当前场景。默认只注册内置 `DayNightCycle`，其他业务逻辑需要在 `workflow::registries()` 中注册。编辑模式不执行 SceneLogic。

## 视口与快捷键

| 操作 | 输入 |
| --- | --- |
| 选择对象 | 在视口中左键点击，或在场景树中选择 |
| 环绕观察 | `Alt` + 左键拖动 |
| 平移视图 | 中键或右键拖动 |
| 缩放视图 | 鼠标滚轮 |
| 聚焦选中对象 | `F`，或 `Frame selected` |
| 移动 / 旋转 / 缩放 Gizmo | `W` / `E` / `R`，或顶部工具栏 |
| 切换操作坐标系 | 工具栏 `Local` / `World` |
| 新建 / 打开 | `Ctrl+N` / `Ctrl+O` |
| 保存 / 另存为 | `Ctrl+S` / `Ctrl+Shift+S` |
| 撤销 | `Ctrl+Z` |
| 重做 | `Ctrl+Shift+Z` 或 `Ctrl+Y` |
| 复制所选子树 | `Ctrl+D` |
| 删除所选子树 | `Delete` |

在文本输入框中编辑时，文字输入优先于视口快捷键。

## 编辑、撤销与预览

编辑会话维护原始场景文档，并最多保留 64 次撤销历史。连续的属性拖动会合并为一次编辑操作。窗口中的 `*` 和底部 `Unsaved changes` 表示存在尚未保存的修改；新建、打开场景或关闭窗口时会提示处理这些修改。

材质/纹理、动画启动配置和 SceneLogic 的草稿需先 Apply；每次 Apply 产生一条独立撤销事务。未应用草稿会在状态栏提示，保存、预览、撤销及切换场景等操作要求先 Apply 或恢复草稿，避免修改被遗漏。面板切换保留草稿；草稿本身不属于场景文件。对象 Inspector 的基础参数仍即时生效。

`Play` 使用独立的运行时场景执行动画和行为，原始编辑文档保留不变。`Stop` 返回编辑状态。预览中的运行时变化不会自动应用回文档。编辑器的导航相机与场景相机分离，保存时不会把编辑器相机加入场景。

撤销目前采用文档快照，不是适用于超大场景的细粒度命令系统。复制、删除会检查场景引用；涉及骨骼、动画目标、行为等复杂引用的操作可能被明确拒绝，错误会显示在状态区域。当前不承诺对任意关联子树自动重映射全部引用。

## 保存与资源

保存采用已有的 Scene IO 流程：用编辑文档实例化场景，再调用 `LoadedScene::save_to_file`。支持的原生几何和图片资源沿用 Scene IO 的侧车文件机制；外部 glTF、GLB、纹理或 HDR 等源文件保持原样，场景文件保存资源引用和作者修改的参数。

另存为会根据目标位置调整资源引用。它不是资源打包：仅复制场景 JSON 不足以迁移依赖外部文件的完整场景。原生资源文件也需要随场景保留。具体能力及边界见[场景 IO 用户指南](../../docs/zh/guide/scene-io.md)。

文件加载、导入和运行时重建在后台执行，失败时显示错误并保留当前场景。项目扫描与恢复写入使用独立后台任务。保存及恢复快照仍会重新实例化文档资源；大模型和较多外部资源可能增加耗时。共享缓存与增量写入是后续优化方向。

## 已支持数据与当前边界

编辑器可以加载和保留 Scene IO 支持的骨骼、蒙皮、Morph、动画、world-marker 等数据。动画、Morph 和蒙皮已有上述面板；world-marker 仍由 Scene IO 保留，尚无专用制作工具。能够往返保存某种数据，不代表界面已经提供完整制作能力。

自定义材质和 SceneLogic 必须由应用注册对应 codec。首版默认注册内置 `DayNightCycle`；其他自定义内容需要扩展注册表后才能加载。遇到未知 codec 时，加载会明确失败并保留当前场景，不会删除未知内容后继续保存。

当前尚未提供：

- Prefab、子场景、跨场景复制与复杂引用的通用重映射。
- CubicSpline 切线/曲线手柄、自动录制、骨骼编辑、Morph 目标制作和可视化行为编排。
- 自定义 Shader 编辑器或自动生成的自定义材质 Inspector。
- 未应用草稿的恢复、恢复历史清理、加载失败场景的缺失资源占位。
- 持久化项目数据库、源模型结构重新导入合并、依赖打包及通用 GLB 导出。

## 代码结构

| 模块 | 职责 |
| --- | --- |
| `session.rs` | 场景文档、选择、撤销历史、修改状态和文档编辑规则 |
| `ui.rs` | 面板布局及基于文档的属性编辑；返回操作请求，不执行文件 I/O |
| `animation_editor.rs` / `animation_preview.rs` | 动画配置、Morph/骨骼检查及隔离的预览控制 |
| `animation_authoring.rs` / `keyframe_editor.rs` | 关键帧、轨道与片段操作、曲线显示及草稿事务 |
| `material_editor.rs` | 内置材质参数、纹理、资源引用及草稿 |
| `logic_editor.rs` | SceneLogic 草稿、DayNight 表单及注册 codec 校验 |
| `viewport.rs` | 导航相机、拾取、Gizmo 和视口交互 |
| `runtime_sync.rs` | 将可直接同步的文档属性修改应用到运行时 |
| `workflow.rs` | 后台加载、导入、保存和运行时重建流程 |
| `display_name.rs` | 显示名称省略、完整提示与稳定的选择标识 |
| `project_assets.rs` / `project_panel.rs` | 磁盘索引、依赖诊断、路径替换与项目面板 |
| `recovery.rs` | 作者快照、完整性验证、发现及恢复 |
| `app.rs` | 引擎生命周期、交互协调、预览切换和确认对话框 |

编辑器依赖引擎与 Scene IO；引擎 crate 不依赖编辑器。未来拆分项目时，可以保留这条依赖方向，并将 workspace 路径依赖替换为独立发布的引擎依赖。
