# Myth Editor

Myth Editor 是位于 `demo_apps/editor` 的独立桌面应用，与引擎共享 Cargo workspace。它使用引擎的公开接口和 `myth_scene_io`，为场景创建、属性编辑、预览及保存提供最小工作闭环。初期留在仓库内便于同步验证引擎变化；应用内部按编辑会话、界面、视口和运行时适配分层，后续可以整体迁移为独立项目。

当前支持标准项目目录与多场景编辑，以及对象/相机动画制作、灯光环境和渲染配置、SSS 资产、材质球预览、场景镜头预览和 Grid 深度遮挡。六个 Showcase 均提供内置演示工程，共 17 个场景变体，支持保存、重载及两种预览模式。项目资源浏览、依赖诊断、恢复历史和带审查的模型结构重新导入继续使用同一套编辑事务。应用面向原生桌面运行，基础界面使用英文；系统安装了支持的 CJK 字体时，场景名称和助手对话自动使用中文字体回退。

**Materials → Open workbench** 提供[材质工作台](../../docs/editor-materials.md)：独立预览未应用的草稿，选择球体、盒体或平面样本，从项目/本地库绑定贴图，并保存可复用材质。预览保留场景主视口，Apply 和贴图绑定均沿用场景 Undo。

底部 **Assistant** 提供[场景创作助手](../../docs/editor-agent.md)：连接 OpenRouter、OpenAI、DeepSeek 预设或自定义兼容服务，通过可查询、可验证的操作创建候选场景，支持实际视口观察、继续调整、整批应用和撤销。粘贴会话 API Key 后自动查询模型，可搜索选择并检查工具调用、图片输入能力；高级设置保留环境变量与手动模型 ID。接入方式、已开放操作及限制均见该指南。

底部 **Previs** 提供[镜头预演工作区](../../docs/editor-previs.md)：Shot 引用场景相机和动画，支持帧范围、FPS、输出尺寸、单帧预览及可取消的 MP4 导出，随场景保存并沿用 Undo。**Asset Library** 提供 24 种按人物、建筑、家具和道具分类的内置白模，支持搜索、网格/列表浏览和 Inspector 预览；也可从 **Window > Asset Library** 打开。Assistant 使用同一目录组装场景，通过 `frame_subject` 构图、`describe_shot` 检查投影，并以 `scope` 校验局部修改。详见[白模库与摄影构图](../../docs/editor-greybox-photography.md)及[来源与许可](third_party/blockout/README.md)。视频导出需 PATH 中的 `ffmpeg`（libx264）和 `ffprobe`，只采样选定动画，不执行 SceneLogic/Behavior。

**Project Resources > Assets** 提供[项目素材库](../../docs/editor-asset-library.md)：导入 GLTF/GLB、3D Gaussian、颜色/数据贴图和 HDR 环境，或保存当前场景的标准材质及贴图依赖。素材复制到项目目录，同一项目多个场景与 Assistant 共享；支持集合、标签、描述、搜索和收藏。选择素材后在 **Asset Inspector** 预览或编辑元数据；导入不会自动放置对象，使用素材时创建可撤销的实例或场景资产。检查器还提供源引用检查、重导入新版本及可恢复的资产回收站。

## 启动

在仓库根目录执行：

```powershell
cargo run -p myth_editor --release
```

应用优先恢复记住的工程；没有可恢复项目时显示 **Projects** 欢迎窗口，可新建、打开或选择最近项目，也可继续编辑独立示例场景。**File > Projects...** 随时打开该窗口；从最近列表移除记录不会删除项目文件。也可以指定项目目录或已有场景：

```powershell
cargo run -p myth_editor --release -- "D:/my-project/scenes/example.mythscene"
cargo run -p myth_editor --release -- "D:/my-project"
```

首次编译会构建引擎和图形依赖，耗时长于后续启动。

无窗口的 GPU 验证可运行 `cargo run -p myth_editor -- --smoke-test`，它使用实际场景、视口和面板生成 `target/editor-smoke.png`（材质与资源）、`target/editor-animation.png`（动画定位与 SceneLogic）、`target/editor-playback.png`（自动推进）、`target/editor-keyframes.png`（关键帧）和 `target/editor-imported-playback.png`（真实 GLB 骨骼动画播放）。会话及保存流程测试使用 `cargo test -p myth_editor`。

项目素材库还生成 `target/editor-project-library.png`。该阶段把小型图片和标准材质实际导入 `target/library-smoke-<ID>/`，验证加载、登记和面板布局，不访问日常项目或模型服务配置。

M3b1 还生成 `target/editor-long-names.png`、`target/editor-project-assets.png`、`target/editor-project-dependencies.png` 和 `target/editor-recovery.png`。smoke 的恢复数据只写入 `target/editor-smoke-project`，不进入日常项目的恢复目录。

M3b2 增加 `target/editor-model-imports.png`、`target/editor-reimport-review.png` 和 `target/editor-cleanup-review.png`，包含真实 glTF 结构变更的候选加载与审查窗口。

材质球与镜头的 GPU 验证可运行 `cargo run -p myth_editor --example workbench_smoke`，生成五张 `target/editor-workbench-*.png`，并断言材质参数改变实际像素、作者场景保持隔离及横竖镜头比例正确。

导入模型后出现播放或材质更新绘制异常时，可使用同一个渲染器反复切换作者场景与播放场景，保存对照截图并检查画面是否稳定。此项回归应使用 Release，以覆盖仅在关闭调试断言时出现的缓存问题：

```powershell
$env:CARGO_INCREMENTAL = '0'
cargo run -p myth_editor --release --example recovery_render_diagnostic -- --import "D:/models/example.glb" --output-dir target/recovery-diagnostic --assert-stable
```

也可将 `--import` 替换为 `--scene`，指定已有 `.myth-scene.json` 或恢复快照。诊断在独立进程中加载资源，不改写输入场景；为比较相同静态画面，稳定性检查会暂时关闭诊断副本的动画启动配置。

## 基本工作流

1. 在 **Projects** 中新建或打开工程，再用 **Project Resources > Scenes** 管理场景。也可使用 `File > New scene` 创建独立场景，或通过 `Open scene...` 打开 `.mythscene`（兼容旧 `.myth-scene.json`）。
2. 使用 `Add` 创建节点、几何体、相机或灯光。内置白模位于 **Asset Library**；可复用项目素材先导入 **Project Resources > Assets**，再通过 Inspector 使用或拖入视口。`File > Import glTF / GLB...` 仍可直接导入当前场景。
3. 在左侧 `Hierarchy` 中选中节点，或在视口中点击可拾取的对象。搜索框按节点名称和 ID 过滤结果。
4. 使用视口 Gizmo 或右侧 `Inspector` 修改对象。`Object`、`Material / Texture` 和 `SceneLogic` 标签分别提供对象属性、资源编辑及场景逻辑。
5. 使用 `Viewport preview` 快速检查动画和内置行为，或用 `Play project` 在独立窗口运行项目 Rust 行为；动画面板的 `Play selected` 播放所选动作。停止预览后用 `Save` 或 `Save scene to new location...`（Save As）保存。项目运行配置见下文 Run settings。

节点属性面板支持名称、可见性和局部位置、旋转、缩放。相机面板提供投影、视场角、裁剪距离等参数，并可指定场景相机。灯光面板提供颜色、强度、阴影开关及对应类型的基础参数。网格面板提供渲染和阴影开关；内置材质面板提供基础颜色，以及 Physical 材质的粗糙度、金属度等参数。

底部 **Project Resources** 分为 **Assets**（项目素材）、**Scenes**（项目场景）、**Source files**（磁盘源文件）与 **Current scene resources**（当前场景引用的资源）。**Asset Library** 是内置白模目录；**Project Tools** 集中显示 Dependencies、Model imports 与 Recovery。Materials、Animation、Previs、Assistant 和 Log 保留各自工作区。

项目素材支持 Grid / List、集合与类型筛选、搜索和收藏。Source files 按真实目录浏览，选中文件后可在 Inspector 导入项目；场景文件可双击打开。Current scene resources 继续支持按 Type / Source / Collection 分组、List / Tiles、模型重复放置和已有实例定位；其中的 Collection 是可撤销的场景元数据，不移动磁盘文件。Materials 集中管理场景材质。日志记录编辑器操作与错误，不接管引擎的完整日志输出。

顶栏保留全局菜单、项目/场景上下文和场景播放控制，`Window` 提供各工作区入口。移动、旋转、缩放和 Local/World 放在视口左上；相机、比例及辅助显示收进右上相机图标菜单。`Editing`、`Animation pose`、`Playing` / `Paused` 区分当前模式。编辑工具仅在场景编辑和姿态制作时显示。

Animation 标题栏的 `Maximize` 扩大时间轴工作区，`Restore` 返回原面板高度；`Reset layout` 恢复动画面板默认高度。面板高度、时间轴列宽及筛选属于会话布局，不写入场景文件。数值和曲线编辑集中在右侧 Inspector。

动画、轨道、节点和资源引用的名称默认最多显示 32 个字符，长名保留首尾并以 `…` 省略中间；较窄的控件还会按宽度截断。悬停查看完整名称及 ID。实际名称、搜索内容、动画绑定和保存数据保持完整；名称输入框仍编辑完整内容。路径列使用稍长的显示预算，避免挤压其他操作。

## 从空场景制作：资源、控制器与代码组件

`File > New empty scene` 创建真正没有模型、相机或灯光的场景；若当前已有工程，新场景直接加入工程。通过 `Add` 逐项创建所需内容，保存和撤销使用普通编辑事务。

六个示例的源文件、镜头、材质、灯光参数及制作边界见[Showcase 制作能力与参数参考](../../docs/editor-showcase-authoring.md)。从空场景复刻示例用于发现通用编辑能力的缺口；当前不承诺所有代码示例都能仅通过 UI 制作。完整演示工程用于效果和配置对照。

- **3DGS**：`File > Import 3D Gaussian...`、**Current scene resources > Import** 或拖入文件会直接导入当前场景，支持 `.ply`、`.mgs`、`.myth-gaussian` 和 Memory Grove `.surfels`。要跨场景复用，先通过 **Project Resources > Assets > Import** 复制到项目素材库。重命名为 `.bin` 的 Grove 源需显式选择 `File > Import Memory Grove surfels...`，避免误认 glTF buffer。选择 Gaussian 节点后在 Object 中编辑显示、照明和阴影属性。
- **资源复用**：Models 表示原始 GLB/glTF 源。`Place in scene` 重新实例化源模型，生成独立的动画、骨骼和节点绑定；已编辑实例的覆盖不会自动成为新实例默认值。3D Gaussian 重复放置共享资源，各节点保留独立组件参数；原生快照和外部引用的区别见下文。删除场景实例不会同时删除库中的源。这是源资产实例化，尚未提供完整的 prefab 覆盖继承、层级模板保存或更新传播。
- **Orbit 相机**：选择 Camera，在 Object 相机属性中 `Add Orbit controller`，再用 `Edit Orbit controller` 调整目标、旋转/平移/缩放、阻尼和角度/距离限制。左拖旋转、右拖平移、滚轮缩放；控制器作为 `myth.orbit-camera` Behavior 保存。两种播放都支持；暂停冻结控制器，停止恢复作者姿态。编辑器内播放仅把场景画面的输入传入行为，面板、弹窗、文字编辑和相机黑边不会开始导航。查看指定镜头时，输入作用于当前查看的镜头。
- **代码组件与演示内容**：GPU 灯光目前由项目代码创建，并由宿主显式注册 codec 和渲染扩展。普通 Add 菜单不提供固定 GPU 模式、Prism 或 Lantern 配方，Object 也没有专用 GPU 制作面板。旧场景和演示组件通过 `demo_support` 兼容层继续读取、保存和预览；已有组件的参数可在通用 SceneLogic schema 表单中查看、编辑。Prism / Lantern 的组合工厂保留为代码和演示支持，不属于普通场景编辑操作。

直接导入场景的 PLY / MGS 外部源继续按 URI 引用，保存不重写源文件。原生 `.myth-gaussian` 导入时保留内容快照，Grove surfels 则转换为无损原生 Gaussian；两者保存后写入 `<场景文件名>.assets` 目录，密集数据不会塞入 JSON。原始路径作为导入来源记录，正常重载使用已保存的原生二进制；再次导入同一原生来源且内容未变时复用资产，源内容改变时创建独立资产。**Current scene resources** 悬停信息分别显示当前 URI 与原始导入路径，原生快照的原始文件不再是加载依赖。

库中保留的模型来源同样参与 Dependencies 和 `Replace path...`，即使场景内已没有实例。Save As、撤销历史和 Recovery 会同步重定位库 URI；在同一卷内保存时优先使用相对场景目录的路径。搬迁工程需保持这些路径关系并携带源模型及其侧文件，跨盘绝对路径或缺失来源应通过依赖面板修复；该流程不会自动复制外部资源。

新生成的普通项目宿主只注册标准行为和项目自己的示例行为，不依赖 GPU 灯场或 Showcase。演示项目模板显式注册 Showcase codec 和渲染适配器。`myth_preview` 不自动注册 GPU 实现；需要它的项目应在源码中显式接入。已有用户项目的代码不会被重写，更新依赖后的适配由项目代码管理。

若旧宿主依赖历史版本自动注入 Grid/Volume GPU 实现，升级后应在项目代码中补充注册和适配器。可参考[纯代码 GPU 预览宿主](examples/gpu_field_host.rs)：它显式注册编辑器私有的 [`myth_editor_gpu_lights`](crates/gpu_lights/README.md)，并通过 `PreviewRenderExtension` 接入渲染。该示例支持 `--describe` 导出目录，以及 `--request <preview-request.json>` 启动已保存的代码组件场景；它不是一个新的编辑器制作模式。

SceneLogic 默认新建目录只包含标准通用类型。项目 **Build / refresh behaviors** 导出的类型目录仍可补充项目组件并创建实例；兼容层能识别已有演示组件，不代表这些类型自动加入普通项目的新建目录。修改项目 Rust 后重新 Build 并启动播放会话，无需重启编辑器。

## 标准项目目录与多场景

**项目以目录为打开和保存目标**。目录中的固定 `project.myth-project.json` 保存工程名称、持久 ProjectId、场景条目及其 SceneId、启动场景和项目渲染配置，由编辑器管理。每份 `.mythscene` 继续保存自己的对象、动画、材质、灯光、环境和镜头。完整目录规范、Rust 开发流程和旧项目兼容规则见[项目目录指南](../../docs/editor-projects.md)。

普通项目的 `code/` 在第一次 **New Rust behavior...** 或 **Run settings > Create Rust project template** 时创建；`.myth-editor/` 按需保存本地偏好、构建产物、恢复快照与临时预览。**Project Resources > Assets > Import** 将素材复制到 `assets/library/`；File 菜单直接导入场景的外部资源仍按原有引用规则处理。

新项目先在相邻临时目录完成场景、原生侧文件及模板准备，再发布到选定目录；准备失败保留当前编辑会话，目标可重试。打开旧项目时，目录内优先使用标准清单，否则发现唯一的 `*.myth-project.json`；多个旧清单需要拖入具体文件或以命令行指定。旧清单不会被自动重命名，场景和项目 schema 不因目录规范改变。

在底部 **Project Resources > Scenes** 使用以下操作：

- **New project...**：在向导中填写项目显示名、父目录和模板。默认勾选 **Create a subfolder**，可单独修改 Folder name，并在 Final project path 查看最终位置；无需先手工创建空目录。Empty 与 Basic 3D 模板生成 `project.myth-project.json`、`scenes/main.mythscene`、`assets/`、README 和 `.gitignore`，分别提供空场景和基础 3D 场景；Showcase 模板生成对应演示场景与宿主。**Open project folder...** 直接选择已有项目目录。新建不会覆盖已有文件，显示名和目录名可以不同。
- **New scene... / Add existing...**：创建工程内场景，或加入已有文件。工程目录内的场景直接登记；目录外的场景需要明确选择工程内新位置，按场景保存流程复制并重定位资源 URI。
- **Open scene**：先选择清单条目，再打开。一次只编辑一个场景；切换沿用未保存场景修改保护，目标完整加载成功后才替换当前场景及资产上下文。
- **Scene name / Apply name**：修改条目显示名，保留 SceneId 和文件路径。名称显示会省略，悬停查看全名、路径与 ID；输入框编辑完整名称。
- **Duplicate active...**：将当前活动场景的作者内容复制为新文件，分配新 SceneId，原文件保留。新副本开始自己的撤销历史。
- **Set startup**：指定工程默认打开的场景。重新打开工程优先恢复工作区记住的有效最近场景，没有有效记录时使用启动项。列表分别标记 `Active` 和 `Startup`。
- **Remove from project**：只移除清单条目，**不删除场景文件或资源**。移除启动项后以剩余首项作为启动项；可以移除至空清单。
- **Project name / Apply name、Save project、Close project**：编辑工程名称、将项目元数据保存到当前根目录，或结束工程编辑。Save project 不再选择 JSON 文件；改显示名也不会重命名目录。

**工程与场景有独立的修改状态。** `Save project` 自动更新当前项目目录内的清单，不替代场景 `Save` / Ctrl+S；在已打开工程内保存场景时，也会提交当前待保存的清单修改。项目名称、启动项和项目渲染配置的修改显示为 `Unsaved project`。新建、加入、复制和移除条目的文件操作同样会提交相应清单；场景 `Save scene to new location...`（Save As）会在新位置保存成功后更新条目路径并保持 SceneId。要保留两份可独立管理的场景，应使用 Duplicate active。首版不提供 Project Save As；工程复制与依赖打包后续单独设计。

清单内场景必须位于工程目录内，使用相对清单目录的路径；场景自己的模型、图片、HDR、LUT 等 URI **仍相对该场景文件所在目录**。这些资源可以在工程外，跨盘可保持绝对路径。普通保存不会重写源 GLB、贴图或环境文件；程序化数据和动画二进制等由现有 Scene IO 原生资源流程保存。复制场景共享源文件，不共享可变的材质覆盖或运行时状态。

保存目标场景及原生侧文件后才提交清单。加载或清单提交失败时保留当前可用会话并显示错误；若目标场景已经写成但清单写入失败，该新文件可能留在目标位置，可独立打开。场景 Save As 保留原文件，不会把目录移动操作混入场景保存。

工程打开期间也可以编辑独立场景，保存后不会自动登记到清单；需要时使用 Add existing。独立场景另存为不能覆盖工程清单或已登记的另一场景；应先打开对应清单项进行编辑。若场景已经保存而清单写入失败，错误会明确报告这一部分完成的状态，内存中的原会话仍保留，磁盘场景不会自动回滚。

在新建项目向导中选择 Showcase 模板，或通过 **File > Create demo project**、**Project Resources > Scenes > Create demo project** 预选模板，再填写名称与父目录。编辑器创建标准工程、`scenes/` 下的场景变体和 `code/` 下的 Rust 预览宿主。六个入口分别为 Portrait、Myth Orrery、Prism Folio、Lantern Court、Memory Grove 和 Lumen Tides；现有目录中的工程、场景及代码不会被覆盖。只需单个示例时，可用 **File > New showcase scene** 的分类菜单。

| 演示工程 | 场景变体 | 主要编辑入口 |
| --- | --- | --- |
| Portrait | Cinematic / Studio / Daylight | SSS profile、皮肤材质、灯光、环境、LUT |
| Myth Orrery | Cinematic / Studio / Daylight | 动画、材质、环境及后处理 |
| Prism Folio | Day / Dusk | Folio_Cycle 动画、玻璃材质、SceneLogic 色散开关、场景相机 |
| Lantern Court | Night / Dawn | 灯光与发光材质、SceneLogic 引导时序和院灯开关、多个镜头 |
| Memory Grove | Awaken / Formed / Points | Gaussian 属性、SceneLogic 展开、点模式、运动光源与阴影对照 |
| Lumen Tides | Tide / Afterglow / Local lights off / Bloom off | SceneLogic GPU 灯场参数、发光体节点变换、场景 Bloom |

每份场景各自保存配置，可逐个打开、修改、保存与重载。变体之间没有继承关系，修改一份不会修改其余场景。GLB/HDR/LUT 使用仓库内的外部源文件；Gaussian 和程序化发光体几何保存为场景旁的原生二进制。模板要求仓库中的 Showcase 资源可用，生成的 Rust 工程也使用当前 SDK 路径；迁移工程时需一起处理这些外部依赖。

新演示工程的 **Play project** 可以直接构建运行；**New Rust behavior...** 会向同一宿主增加自定义行为，并保留模板显式接入的 codec 与 GPU 渲染扩展。Viewport preview 通过演示兼容层支持这些组件，File 的模板入口只用于创建示例内容。Lantern 默认从完全点亮的 6 秒状态开始，可在通用 SceneLogic 表单将 `start_time` 设为 0 查看引导动画，`loop_sequence` 启用循环；预览时 G 重播、L 切换院灯。Grove 的展开/点模式等同样由已有行为控制。Lumen 的 512 / 2048 档属于该代码示例的参数，不是编辑器的通用 GPU 灯光模式；GPU 分配只存在于预览会话，不写入 JSON。演示内容与使用方式见[演示工程指南](../../docs/editor-showcase-projects.md)。

**Viewport preview 和 Play project 都使用当前编辑场景**：前者在编辑器内预览已注册行为，后者编译并启动项目独立宿主。启动场景目前用于打开工程时的默认选择，尚未实现按启动项执行多场景流程、脚本切换、同时运行多个场景或项目全局状态。独立场景仍可直接打开，不要求创建工程；项目 Rust 构建需要工程上下文。

也可无窗口生成并逐个重开验证 Portrait 工程：

```powershell
$env:CARGO_INCREMENTAL = '0'
cargo run -j 1 -p myth_editor --release --example project_portrait
```

默认输出项目目录 `target/m6a-portrait-project`，其内部清单为 `project.myth-project.json`；使用 `-- "D:/MyPortrait"` 可指定新目录。已有项目只打开并验证，不覆盖已有修改。验证会检查三份场景的资源可用性；完成后在编辑器中使用 **Open project folder...** 打开该目录。

生成全部六个演示工程并逐场景检查资源，可运行 `cargo run -j 1 -p myth_editor --example showcase_projects -- "D:/MythDemos"`；默认输出 `target/showcase-demo-projects/<slug>/`，每个项目各有 `project.myth-project.json`。已有项目只会打开验证。画面对照分别使用 `showcase_parity`（Portrait / Orrery）与 `showcase_remaining_parity`（其余四项）示例；后者默认将原生、编辑器场景镜头与保存重载的截图写入 `target/editor-showcase-remaining-parity/`。

## 项目资源、重新导入与恢复（M3b2）

旧目录模式通过 `File > Choose asset folder...` 或 **Project Tools** 的同名按钮选择资源浏览与恢复目录；它本身不创建工程清单。打开正式工程后使用清单所在目录；要另选资源目录，先 Close project。新建独立场景以所选目录作为资源基目录，已打开场景保持自己的资源解析基目录。

启动工作目录的 `.myth-editor/workspace.json` 分别记住资源浏览目录和正式项目目录；旧的非标准清单选择仍保留精确恢复提示。工程目录下的 `.myth-editor/project.json` 保存导航相机、恢复策略和按 ProjectId 区分的最近场景。同目录的多个清单不会按场景显示名猜测最近项。设置修改后在后台保存，正常退出时写完最新设置。正式工程的各向异性过滤以清单为准，旧目录模式仍读取原偏好。换一个工作目录启动时使用该目录自己的项目记录。配置损坏或项目已不存在时显示原因并保留可用的独立场景入口。

**Project Resources > Source files** 按目录浏览模型、Gaussian、图片、环境贴图和场景等源文件。选中文件后，Inspector 提供支持类型的 **Import to project**；场景可双击或通过 **Open scene** 打开。托管素材载荷及原生侧车等支持文件默认隐藏，开启 **Show support files** 后可查看。**Project Tools > Refresh** 重新扫描磁盘。索引跳过 `.git`、`target`、`node_modules`、`.myth-editor`、符号链接及 Windows junction；默认最多列出 10,000 个资源、检查 50,000 个目录项、深入 32 层，达到限制或遇到访问错误时会提示。

**Project Tools > Dependencies** 按 URI 合并当前场景直接引用的文件，显示 Available、Missing、Inaccessible 或 Remote / unverified，并提供问题过滤。悬停查看完整 URI、解析路径和引用数量。项目之外的本地资源同样有效；本地诊断不下载远程 URI。glTF 内部引用的 `.bin` 和图片由实际加载器检查，当前列表不会递归展开模型内部依赖。

当前本地依赖每 5 秒检查一次文件大小、修改时间和可用性。变化后显示 `Changed`，直到重新载入场景资源；不会自动替换正在编辑的内容。这是元数据轮询，不是内容哈希监控：大小和修改时间均不变的内容变更不会触发提示，模型内部侧车文件也不会单独轮询。模型重新导入的审查阶段另有源文件与本地 glTF 侧车的内容校验。

- **Replace path...** 将同一 URI 的全部引用替换为选中的文件，保留资源 ID、材质覆盖值和动画配置。候选场景完整加载成功后才应用，产生一条 Undo 记录；失败保留当前场景和运行时。不会移动或改写外部文件。
- **Reload referenced resources** 重新读取引用文件并重建运行时，保留当前作者文档和撤销历史，适合源纹理、几何内容更新后的检查。源模型新增/删除节点或轨道时，应使用下面的 Model imports 审查结构合并；已跟踪模型的来源布局不匹配时会拒绝重新载入，避免按旧索引绑定到错误资源。

**Project Tools > Model imports** 保存通过编辑器新导入 glTF/GLB 的初始基线。`Review reimport...` 比较初次或上次合并的来源数据、当前作者文档和最新源模型；显示节点/clip 的增删、更新、保留的覆盖值和冲突。无冲突的候选会先完整加载，再开放 `Apply reimport`；Apply 对应一次 Undo。应用前再次校验当前文档与源文件，审查后源文件发生变化时需要重新审查。`Repair source...` 可修复模型移动后的路径，包括只有层级、没有网格资源的模型。

匹配使用导入基线中的唯一来源名称，不使用用户后来修改的显示名或 glTF 数组索引。因此，来源索引重排仍能保留已有节点 ID、绑定和作者参数。当前支持来源节点及动画轨道增删，以及未被用户修改的来源值更新；已编辑的字段保留作者覆盖。来源改名按删除旧对象、增加新对象处理。匿名/重名对象、拆分 primitive 的不稳定身份、共享资源关系歧义、删除有作者修改或外部引用的内容都会阻止合并，要求先处理冲突。

包含 Morph 默认值或权重轨道的模型暂不提供结构重新导入，因为导入器尚未持久化可用于重映射的目标身份；它们原有的编辑、播放和保存能力保持可用。骨骼来源可以更新，但同一骨架已有作者修改、来源又重排关节时会报冲突，避免错配逆绑定矩阵。

旧场景若未记录基线，仍可加载、保存及重新载入现有资源，但不能可靠推断哪些值是用户修改，因此不自动补造基线。需要通过新导入建立跟踪。基线保存在场景的可选 `editor_metadata` 中，随保存、Save As、Undo 和恢复快照往返；来源路径及基线中的 URI 使用绝对路径，跨机器迁移后需要修复来源。这个字段由编辑器解释，引擎运行时只负责保留。

新记录使用 v3 精简基线：动画轨道保留结构与逐轨 SHA-256 摘要，用于判断作者是否修改曲线，不再在元数据中复制完整采样数组。作者动画仍保留全部关键帧，保存时写入原生二进制文件。兼容读取 v1 完整基线和 v2 压缩基线，打开或保存时迁移为 v3；原有基线来自历史来源数据，不会用当前作者修改覆盖它。迁移不改写源 GLB、纹理或环境文件。旧 v2 基线的解压结果仍限制为 64 MiB。

Undo 恢复作者文档，不会回滚外部 glTF/GLB 的文件字节。若恢复的旧文档与当前源文件布局不兼容，运行时重建会被拒绝，当前可用场景保持不变；需要先恢复对应源文件版本。普通贴图、buffer 内容或材质参数变化可重新载入，不要求源文件字节与导入时完全相同。可同时恢复旧源资源内容的版本缓存留待后续实现。

**Project Tools > Recovery** 提供 `Snapshot now`、`Automatic snapshots (60 s)` 和历史恢复列表。默认每 60 秒检查一次，仅在未保存的作者文档变化后创建新快照；正在拖动、编辑尚未提交或面板有未 Apply 草稿时会等待。预览期间不触发自动快照，运行时动画、SceneLogic 时钟和编辑相机不参与恢复。

快照位于 `<project>/.myth-editor/recovery/<uuid>/`。每份快照有独立场景文件、所需原生侧车资源及最后发布的 manifest；未完成或损坏的记录不会遮挡其他有效快照。正式场景文件不会被自动保存覆盖。外部模型、图片等仍引用源文件，因此恢复快照不是完整项目资源打包。

启动后的项目扫描会发现已有快照，状态栏 `Recovery (N)` 和 `File > Recovery snapshots...` 均可进入列表。Restore 沿用当前场景的未保存修改处理流程，成功后打开一个**未保存**的恢复场景并保留原正式文件路径；只有之后显式 Save 才更新正式文件。无路径的新场景恢复后仍需要 Save as。

`Keep latest per saved scene` 默认 20；`Review cleanup...` 列出按正式场景路径分组后超出数量的快照，确认后才删除。每行的 `Delete...` 可以审查单项删除。保留数量不是后台自动删除开关。没有正式路径的快照无法可靠区分为不同未保存场景，因此不参与批量淘汰。

当前场景、已保存基线、Undo/Redo、编辑事务和其他恢复快照仍引用的资源目录会受到保护，单项删除也不能绕过。执行前重新检查路径、内容和引用，只删除审查过的已知文件；不完整记录、未知文件、符号链接或 junction 不会被递归清空。恢复中的原生资源可能引用快照目录，应先正常保存恢复场景；若撤销历史仍引用旧资源，相关快照继续保留。未 Apply 草稿恢复、共享资源缓存和操作系统文件事件监听属于后续工作。

## 动画、骨骼与 Morph

1. 导入含动画的 glTF/GLB，打开底部 `Animation`；也可选中普通节点，通过 `Player tools > Add rotation clip` 创建四秒旋转动作。
2. 选择播放器及动作，点击 **Play selected** 即可自动创建预览并播放。已进入预览时，也可以选择另一个动作再点击此按钮。
3. 使用 Pause、Resume 控制整个预览场景，暂停后可单步推进 `1/60 s`。拖动时间滑块定位当前动作会自动暂停模拟；定位仅计算动画，不执行 SceneLogic。已启用动作可用 Resume 继续；尚未启用的动作使用 Play selected 开始播放。
4. 点击 `Stop` 恢复编辑状态，然后保存。预览时刻、模拟后的变换和逻辑时钟不会写回初始配置。

glTF/GLB 导入会注册全部动画，**动作默认不启用**，由场景作者决定哪些动作自动播放。因此，仅点击顶部 `Viewport preview` 可能看到静止模型；拖动时间轴仍可以采样禁用动作。Play selected 为这个流程提供显式播放入口，已有场景无需重新导入。

Play selected 只修改隔离预览：启用当前播放器与所选动作，在该播放器内停止其他动作的混合，并将所选权重设为 1。其他播放器继续按原有状态运行，场景逻辑也参与预览。它沿用非零播放速度，零速度临时恢复为 1，保留当前时间；已结束的 Once 动作会按播放方向重新开始。Stop 后全部恢复作者配置。

要让整个场景或保存后重新加载的场景自动播放，在停止预览后打开 `Startup / actions > Startup configuration`，启用 `Player enabled` 和所需的 `Action enabled`，关闭 `Start paused`，设置非零播放器/动作速度及合适的权重，点击 **Apply startup settings**，再保存。顶部 Viewport preview 始终遵循这些启动配置。

播放器支持添加/删除已有 clip 的动作，并显式选择轨道目标节点。时间轴显示目标及关键帧分布，悬停查看插值和完整来源；`Library / morph > Clip library` 列出片段。时间显示的三位小数仅是显示精度，不会改写播放游标。

## 对象与相机录帧（M3c1）

在底部 `Animation` 选择 `Authoring`，打开制作工作区。`Playback / startup` 保留场景播放及启动配置；右侧 `Keyframes` 提供逐通道数值和曲线草稿编辑。两个动画页共用单行轨道布局，左侧是对象与通道，右侧是关键帧和统一时间尺。

制作相机运镜的完整流程：

1. 在场景树选中相机，点击 `New TRS clip`。相机默认记录位置和旋转（T/R），普通对象默认 T/R/S；同一个 Clip 和 Action 中创建这些轨道，并自动进入制作模式。
2. 将游标设为 `0 s`，在 `Editor camera` 下导航取景，点击 `Capture editor view (TR)`。它将编辑器视角换算为所选场景相机的局部位置和旋转，写入当前时刻。
3. 将游标设为 `2 s`，重新取景并记录；再在 `4 s` 记录第三个机位。时间可以超过当前片段时长：视口暂时保持末帧，录制后自动延长片段。
4. 点击时间尺或关键帧，视口立即采样对应姿态。制作区的 `Play` / `Pause` 只播放所选动画，不执行 SceneLogic。通过视口相机菜单的 `Look through selected` 检查相机运镜；切回 `Editor camera` 可以继续导航及使用 Gizmo。
5. `End pose` 返回场景默认姿态；`Viewport preview` 使用正式启动配置及活动场景相机。保存并重新打开后，轨道、关键帧和启动配置保持不变。

普通对象可在制作模式下用 Gizmo 或 Object 面板的局部位置、旋转角度、缩放调整姿态，再点击 `Capture TRS`。T/R/S 勾选决定本次记录的通道，缺失轨道及目标绑定会自动补齐；相同时间的关键帧被更新。录制一次对应一次 Undo，不要求逐帧 Apply。捕捉相机视角始终记录 T/R，保留缩放与镜头参数；父变换无法表示为有效局部 TRS 时会报错并保留原数据。

制作姿态保存在独立运行时，调整姿态本身不会修改场景默认 Transform 或 rest pose。**只有 Capture 才写入关键帧**；Seek、播放、结束制作或切换场景会放弃尚未记录的临时姿态。保存只保存已记录的数据。动画更新先准备所有受影响播放器再安装，普通录帧不会重新读取 GLB、纹理或重建材质和骨骼资源。

`Clips` 菜单中的 `Manage action / clip` 支持重命名 Action / Clip、复制独立动作，以及移除动作。副本拥有独立片段，默认不随场景启动，避免与原动作叠加播放。勾选 `Delete clip if no actions use it` 时，移除动作会同时删除已无引用的 Clip；其他动作仍引用它时保留。同一菜单的 `Unbound clips` 可删除未被任何动作引用的片段。共享 Clip 录制前需 `Make unique`，避免修改其他实例。暂停制作时可删除关键帧或轨道；最后一帧和最后一条轨道通过移除整个动作处理。删除与复制均支持 Undo / Redo。

本阶段支持局部 TRS 制作，旋转内部保留四元数；Morph 可预览并通过关键帧面板编辑。Capture 不覆盖 Cubic 通道；已有 Cubic 帧可以在时间轴移动、复制、删除，并在数值面板修改帧值和切线。自动录帧、图形切线手柄和 FOV 等镜头参数动画仍属后续阶段。

### 多轨时间轴与批量关键帧（M3c2）

Authoring 面板现在直接显示轨道行和菱形关键帧。点击时间尺或关键帧定位姿态；播放时定位会暂停。点击选择单帧，Ctrl 点击切换选择，Shift 点击选择范围；在轨道空白处拖动可框选多个轨道的帧。拖动已选关键帧时显示候选位置，松开后一次提交整组移动，Escape 取消。Undo / Redo 对应整个操作。

`Copy` / `Paste` / `Delete` 操作当前选择；时间轴获得焦点时也可使用 Ctrl+C、Ctrl+V 和 Delete，不会同时删除场景对象。粘贴将最早复制的关键帧放在游标处，其余保留相对时间与轨道绑定。当前剪贴板限定原 Clip 和匹配的轨道/目标/插值类型；修改轨道结构后若身份不匹配，会拒绝粘贴。移动或粘贴遇到已有时间戳冲突会提示，不会覆盖其他帧；删除不能令轨道变为空。删除整个动画仍使用 `Manage action / clip → Remove action`。

`Frames` 按所选 fps 吸附，`Seconds` 按秒间隔吸附，`Snap off` 保留连续时间。fps 只控制制作吸附和标尺显示，动画仍以秒保存。共享片段允许选择、复制与预览；修改前先 `Make unique`。

长动画可直接拖动轨道底部的水平滚动条，或使用 Shift+滚轮、中键拖动。`Fit clip` 将整个片段缩放到可见范围；`+` / `−` 或 Ctrl+滚轮缩放；`Playhead` 将当前播放时间带回可见范围。这些导航操作不修改关键帧，也不会暂停或定位播放。普通滚轮上下浏览轨道，轨道区域使用面板剩余高度，不再限制最多五行。

`Find tracks…` 搜索对象、通道和来源路径；`Selected object` 只显示场景选中对象的轨道；`Group by object` 按目标对象分组并可折叠。拖动名称列与时间区域之间的分隔线可调整列宽，悬停查看完整名称。点击关键帧会同步右侧 `Keyframes` 的播放器、动作、轨道和帧；跨动作切换若涉及未提交草稿，需要先 Apply 或 Revert，切换面板不会丢弃草稿。

Keyframes 有未提交草稿时，暂时停止跨面板关键帧联动，仍可在 Inspector 内继续编辑。Apply 或 Revert 后恢复联动，避免插入、删除或移动草稿帧后误用源片段的帧索引。

右侧 `Keyframes` 数值面板支持 Linear / Step / CubicSpline 显式转换。转换到 Cubic 创建平坦切线，转换离开 Cubic 保留帧值并移除切线，因此会改变帧间运动。Cubic 帧可修改值及 Incoming / Outgoing 切线，`Flatten selected tangents` 将两端导数置零；切线单位为每秒，四元数切线不会被当作旋转归一化。曲线图使用引擎相同的 Hermite 插值，包含超出帧值范围的曲线变化。数值修改仍通过 `Apply clip changes` 一次提交，或用 `Revert clip draft` 放弃。

无窗口 Release GPU 验收：

```powershell
$env:CARGO_INCREMENTAL = '0'
cargo run -p myth_editor --release --example animation_authoring_smoke
```

输出 `target/editor-animation-authoring-*.png`，覆盖 0/2/4 秒镜头、返回默认姿态、删除和撤销恢复，并比较实际场景视口像素。

## 关键帧数值与曲线编辑（M3a）

点击时间轴关键帧可打开右侧 `Keyframes`，也可直接选择 Inspector 的同名页。制作、播放和数值面板同步选择目标；数值面板编辑片段草稿，底部面板控制隔离的运行时预览。

一个无需外部模型的制作流程：

1. 选中 Box，在 `Keyframes` 中选择 `Translation`，点击 `New clip for selection`。这会创建一秒片段，并在零秒记录当前局部位置。
2. 在 `Insert at` 输入 `1`，点击 `Copy selected value here`，然后在关键帧列表选中一秒的帧，修改 XYZ。
3. 点击 `Apply clip changes`，再点击 Play 查看运动；Stop 返回作者初始位置。最后保存并重开场景。

面板支持 Translation、Rotation、Scale 和 Morph 权重关键帧。可修改选中帧的时间和值，插入、删除、调整片段名称/时长，并选择 Linear 或 Step 插值。时间变化会同步重排对应值；移到已有关键帧时间时，使用移动帧覆盖该时间的旧值。插入相同时间也会替换旧值。不会删除最后一帧，也不会通过缩短时长截掉已有关键帧、事件或动作起始位置；超出末尾的新关键帧会延长片段。

旋转使用 XYZW 四元数并归一化；Morph 系数保持独立且维数固定。组件图显示前四个通道；四元数 Linear 轨道按球面插值显示，Step 显示阶梯，Cubic 显示 Hermite 曲线预览。超过 4096 个关键帧的图使用保留极值的概览，并明确标注；这不会减少保存的关键帧。Cubic 数值与切线编辑和时间轴批量操作见上方 M3c2；图形切线手柄仍属后续阶段。

`Record authored pose here` 在指定时间记录目标节点的作者 Transform 或 Morph 默认值。需要记录另一个姿态时，先 Apply 当前草稿，再调整目标对象并回到制作面板记录；它不会把运行时预览姿态当作作者输入，也不会自动连续录制 Gizmo 操作。

多个动作可共享同一片段，修改帧值会影响所有引用。用 `Make clip unique for this action` 创建独立副本后再制作，只影响当前动作。`Track structure` 支持添加/删除轨道并同步其目标绑定；结构修改要求片段已独立，且不能删除最后一条轨道。

片段修改暂存在草稿中，一次 Apply 对应一次 Undo；Revert 放弃草稿。未 Apply 时禁止切换片段、保存或进入预览。动画启动配置与关键帧草稿互斥编辑，避免结构变化丢失另一份草稿。

选中带 Morph 的节点后，可以在动画面板编辑初始权重。各权重是独立的有限系数，不会自动归一化。蒙皮区域显示骨骼、绑定模式、关节及引用节点，可跳转检查；当前不制作骨骼或绘制蒙皮权重。

## 材质、纹理与环境

底部 **Materials** 是场景材质库，包括尚未应用到网格的材质。可以搜索、选择、重命名、新建、复制、删除未被引用的材质，并应用到当前选中网格。名称可重复，资源 ID 与共享关系保持稳定；列表使用短名称，悬停查看完整名称及 ID。

选中材质后，右侧 Inspector 编辑其参数。`Preview sphere` 在中央视口打开独立材质球与棚拍灯光，Apply 后刷新预览；`Back to scene` 返回场景。材质球、灯光和预览相机不进入作者文档、撤销历史或保存文件，也不执行作者场景的动画与 SceneLogic。新建、打开或恢复另一场景时关闭原材质预览。

材质以资源为单位共享。面板显示引用它的网格数量，修改共享材质会影响全部引用对象。`Mesh material` 可更换引用，`Make unique for mesh` 为所选对象创建独立副本，`Duplicate asset` 复制资源。支持新建 Physical、Phong 和 Unlit 材质。glTF 材质编辑写入场景覆盖值，保留来源，不改写源模型。

`Material / Texture` 提供内置材质参数、渲染状态和纹理槽。Physical 包含透明/透射、清漆、Sheen、各向异性、虹彩、SSS、SSR 等扩展；相关功能开关与参数都需要配置。纹理槽支持 UV 通道及变换。修改后点击 **Apply changes** 更新场景，或 **Revert draft** 放弃草稿。高级参数和资源绑定可能触发异步重建，完成后才替换编辑场景。

通过 `File > Import texture...` 或材质面板导入图片，随后将其绑定到材质槽。普通图片默认 sRGB 并生成 mipmap；法线、粗糙度等数据贴图应在纹理检查器中切换为 Linear 后 Apply。同一纹理资源的颜色空间会影响全部引用它的槽；需要不同解释时应使用独立纹理资源。

`File > Import HDR environment...` 同时设置 IBL 与全景背景；材质面板的 `Import HDR` 只导入资源。顶部或 Inspector 的 **Environment** 打开独立环境设置，无需取消当前对象选择。切换到 Environment 或 Render 会退出材质球预览，以便在作者场景中观察设置效果。具体来源及导入范围见下节。

已注册自定义材质可以检查参数及 Shader 合约，当前保持只读。其参数、uniform 字节和 Shader 合约必须由 codec 一致重建，不能把任意 JSON 修改当作有效的着色器编辑；通用编辑 API 属于后续阶段。

## 灯光、环境与渲染设置

这些控件修改作者场景，可撤销、重做并随场景保存；Play 期间只读。数值参数即时生效，调色板通过 `Apply color` 确认；仅打开调色板不会修改原始 HDR 颜色。已有材质、动画或逻辑草稿需要先 Apply 或 Revert。

**Environment** 将三种来源分开展示：

- **Ambient light**：固定基础环境光。编辑器初始场景显式设置 RGB `[0.2, 0.22, 0.28]`，因此关闭默认平行光后仍有照明；它不是隐藏灯光节点。点击 `Clear ambient` 归零，或编辑颜色和 HDR 数值。
- **Image-based lighting (IBL)**：选择场景已有纹理，设置强度、旋转和烘焙尺寸；`Disable IBL` 将强度归零并保留来源，`Clear stored IBL map` 清除贴图引用。它们不改变 Ambient 或背景。
- **Background**：纯色、渐变、纹理或程序化天空。贴图支持全景、Cubemap 或屏幕背景，按纹理维度筛选；程序化天空可设置日月方向、亮度、星图与大气参数。Day / Night 逻辑可在 Play 时更新天空。

`Import HDR for IBL...` 只替换照明贴图，`Import HDR for background only...` 只替换可见背景，`Import HDR for IBL + background...` 同时替换两者。导入保留原强度、旋转和 Ambient；如果原 IBL 强度为零，需手动恢复强度。外部 HDR/EXR 继续按路径引用，不重写源文件。

程序化天空会自动生成 IBL，优先于保存的环境贴图。此模式下禁用单独目标导入，避免意外改变另一种来源；可先切换背景模式，或明确导入到 IBL 和背景两者。普通颜色与贴图背景只负责显示，不会自动提供照明。

**灯光**在对象 Inspector 中编辑，Add 菜单支持 Directional、Point、Spot 和 Rectangle。可设置类型、颜色、强度、距离、聚光锥角及矩形尺寸。`Cast shadows` 控制阴影；`Shadow settings` 提供贴图尺寸、Depth/Normal bias、PCF/PCSS、方向光级联数量/分割/距离，以及软阴影半径和采样数。关闭阴影保留原设置。矩形灯阴影使用当前渲染器的中心投影近似。

**Render** 提供场景默认的曝光、色调映射、颜色调整、3D LUT、暗角、颗粒、Bloom、SSAO、SSGI、SSR 和 SSSS。质量预设会更新实际参数，手动修改后标为 Custom。当前所有镜头共享这些场景默认值；独立镜头后处理覆盖尚未实现。

抗锯齿在每个相机 Inspector 的 **Anti-aliasing** 设置，支持 None、FXAA、MSAA、MSAA + FXAA、TAA、TAA + FXAA。镜头参数和 AA 随场景保存。MSAA 目前提供附件格式共同保证的 1x/4x；大于 1x 时现有渲染管线停用 SSGI/SSR。FXAA、TAA 和后处理需要 High Fidelity 路径，编辑器默认使用该路径。

**Render → Editor camera** 默认继承活动场景相机的 AA，保留独立的导航姿态、FOV 和近裁剪面，因此自由观察场景时也能预览抗锯齿。取消 `Inherit AA from active scene camera` 可以单独配置；`Copy AA to editor override` 以当前场景 AA 作为覆盖的起点。没有活动相机时使用编辑器自己的配置，默认 FXAA Medium。精确复现构图、投影和镜头动画时，仍应使用场景相机视图。

编辑器相机设置保存在 `.myth-editor/project.json`，不修改作者场景或撤销历史。**Project rendering → Anisotropic texture filtering** 在正式工程中保存在 `.myth-project.json` 清单，旧目录模式继续保存在编辑器偏好；默认 4x，与桌面 showcase 一致。RenderPath、设备选择等其他全局策略尚未提供项目面板。曝光、环境和后处理仍由场景共享。

**SSSS 注册表**通过场景资产管理：在 **Materials → SSS profiles** 创建、复制或使用 Portrait skin 预设，选中后在 Inspector 编辑散射颜色、半径和显示名，再 `Apply changes`。将 profile 绑定到所选 PBR 材质，并启用材质 SSS 功能和 Render 中的 SSSS。共享 profile 会影响所有引用材质；被引用的 profile 不能直接删除。文件保存稳定资产 ID，加载时重新注册运行时槽位，无需手动维护注册表索引。

`File → Import and apply color LUT...` 接受 `.cube` / `.bin` 三维调色文件，也可从 Render 面板导入。导入成功后应用到场景调色，可撤销；贡献比例保留原值，可在 Render 中调整。**Project Resources > Source files** 可浏览 `.cube` 和 `luts` 目录内识别出的 `.bin`，应用 LUT 使用文件菜单或 Render 面板。源文件按路径引用，保存及另存为不重写源文件。Scene IO v5 支持此类型并兼容 v1–v4 场景，包括原生动画 sidecar。

参数归属与使用方式见[渲染设置指南](../../docs/editor-render-settings.md)。

Release GPU 回归命令：

```powershell
$env:CARGO_INCREMENTAL='0'
cargo run -p myth_editor --release --example workbench_smoke
```

该回归比较无照明、Ambient、HDR IBL、阴影开关/撤销、曝光以及连续 TAA 镜头画面，截图输出到 `target/editor-workbench-*.png`。

## 从 Showcase 创建可编辑场景

`File → New showcase scene` 提供 **Portrait** 和 **Myth Orrery**，各含 Cinematic、Studio、Daylight 三套预设。需要仓库 `examples/assets` 中的模型、HDR 和 LUT；缺失资源会报告错误并保留当前场景。新建采用通常的未保存修改保护，并切到场景相机的固定画幅。

这些场景与原 showcase 共用镜头、灯光、环境、后处理和预设代码，模型动画来自 GLB。可以在编辑器中调整材质、SSS、镜头和灯光，然后 Save、Open、Play。静止编辑模式显示作者姿态；查看与运行中 showcase 相同的动画姿态时使用 Play 或动画时间轴。外部模型、HDR、LUT 保留来源，场景保存作者覆盖和动画数据。

`cute_girl.glb` 中的量化 Morph 现已正确解码，保留全部 152 个表情目标；可通过普通 glTF 导入流程使用。Portrait 模板另外配置了 showcase 的皮肤材质、SSS、光照和调色，单独导入 GLB 不会自动带上这些应用配置。

```powershell
$env:CARGO_INCREMENTAL='0'
cargo run -p myth_editor --release --example showcase_parity
```

此回归对 Portrait / Orrery 六套预设的 0 秒和 1 秒，比较原 showcase、编辑器场景相机、保存重开三者的 GPU 图像，并验证自由相机继承 TAA 与独立 MSAA 的连续帧。输出到 `target/editor-showcase-parity`。其余四个示例现由独立的演示支持层加载；模板画面验证不代表具备相应的纯 UI 制作入口。演示内容见 [演示工程指南](../../docs/editor-showcase-projects.md)。

## SceneLogic 与行为组件

右侧 `SceneLogic` 可以查看全部实例，或过滤与所选节点关联的行为。每个实例有稳定 ID、Scene / Node owner、Enabled 和 BeforeAnimation / AfterAnimation 阶段。同一个节点可挂载多个同类型实例；owner 与 target 等声明引用分别保存。

在默认展开的 **Add behavior instance** 选择类型，设置 owner 和必填引用后 **Add instance**；选中实例后编辑参数并 **Apply**。类型描述支持 bool、数值、字符串、枚举、向量/颜色和节点/资产引用表单，必要时仍可编辑 JSON 草稿。Duplicate 分配新实例 ID；Remove、参数修改、启用/阶段调整和顺序操作均进入撤销历史。Move earlier / Move later 调整阶段内执行顺序，阶段优先于列表顺序。

顶部 **New Rust behavior...** 用于创建新的项目类型：填写 **Module / file name**、**Stable type ID**、**Display name**，选择 **Owner** 为 Node 或 Scene，点击 **Create source**。默认工程生成 `code/src/behaviors/<module>.rs`，由 `code/src/generated_behaviors.rs` 汇总注册，随后需要 **Build / refresh behaviors** 才能在类型下拉框中添加实例。未配置 Rust 时按 Run settings 的 SDK 路径初始化代码；已有同名文件不会覆盖，创建源码不自动编译。未修改的旧模板入口可自动接入注册，手动修改过的 `main.rs` 则按创建结果中的片段手动接入。

不同逻辑分别创建并注册不同类型；同一逻辑要用于多个对象时，重复 **Add instance** 并分别设置 owner 和参数即可，不需要复制源码。删除场景中的实例不会删除项目类型。

实例类型旁与添加区域均有 **View source**，可在编辑器的只读 **Behavior source** 窗口直接查看 Rust，使用 **Reload from disk / Open externally / Copy code / Copy path**，或 **Build / refresh behaviors**。尚未构建、类型目录不完整时，顶部 **Project code** 可查看项目注册或入口文件。查看代码不会提交参数草稿或改变场景。

编辑器注册内置 **Day / Night Cycle、Rotator、Follow Camera**。昼夜循环提供初始时刻、累计天数、纬度、速度、太阳/月亮方向光与光强；关闭时钟推进仍会更新绑定光源和天空。Rotator 按局部轴与角度/秒旋转节点。Follow Camera 以相机为 owner，绑定另一个目标节点及世界偏移，默认在动画之后读取目标姿态并跟随，尊重父节点变换。

动画播放/停止/速度控制通常选择 BeforeAnimation，镜头跟随和最终姿态修正选择 AfterAnimation。每个回调前刷新世界矩阵，无需额外 late_update。编辑模式、姿态采样和渲染不执行生命周期；模拟时首次更新前 on_start，禁用/删除/正常关闭后 on_stop。原生 callback 的错误会停用出错实例并记录诊断，已发生的原生修改不会事务回滚。

项目自定义行为的目录通过构建宿主取得；编辑器加载其元数据生成表单，不在自身进程加载项目 Rust 类型。未知或版本不匹配的行为保留原始数据，仍可打开和保存；Viewport preview 明确提示并跳过缺失实现，完整执行使用 Play project。自定义材质的 codec 加载规则没有改为宽松。

保存使用场景 **v7**，保留 v6 引入的实例 ID、owner、enabled、phase 及原有 params / state / refs。v2–v5 旧场景为行为生成确定性 `legacy/behavior/{index}`，默认 Scene / enabled / BeforeAnimation，首次保存后固定 ID；v6 已有身份及原生动画侧文件引用保持不变。详细契约见[行为组件指南](../../docs/behavior-components.md)。

## 项目 Rust 与独立运行

1. 新建或打开工程，点击顶栏 **Run settings**。
2. 核对 **Myth SDK root**，点击 **Create Rust project template**，生成 `code/Cargo.toml`、`code/src/main.rs`、`code/src/behaviors.rs`。已有 `code/` 会拒绝覆盖；已有代码可填写 Manifest / Package / Binary 后 **Apply build configuration**。
3. 点击 **Save project**，在当前项目目录内保留 `rust: { manifest, package, bin }` 配置。manifest 相对工程目录，必须指向工程内的 Cargo.toml。模板通过本地 path 依赖 Myth SDK，迁移机器后需修正 `code/Cargo.toml` 的依赖路径。
4. 点击 **Build / refresh behaviors**。构建成功后，宿主 `--describe` 导出类型目录；在 SceneLogic 给 Box 添加 **Project Spinner**，Apply 后点击 **Play project**。
5. 在独立窗口观察场景，使用 **Pause project / Resume project / Step project / Stop project** 控制；Step 在暂停时推进 `1/60 s`。
6. 从 **View source → Open externally** 修改对应 Rust 文件，停止旧宿主并重新 Build / Play。只重建、重启项目宿主，无需重启编辑器；当前没有运行中热重载。

Play project 会先为**当前已 Apply 但可以未保存的场景**创建临时快照，再构建并启动项目程序。源资源仍按原场景目录解析，原始场景文件不因 Play 被覆盖。宿主使用实际 codec 严格校验类型、版本和引用；失败保留作者状态，构建与运行诊断显示在 Run settings。运行中变化不会自动写回作者场景，Stop 后保留未保存标记和撤销历史。

打开工程不会自动运行 Cargo 或项目代码。Build 会显式运行 Cargo 和独立宿主的描述入口；元数据是数据，原生项目程序仍可使用普通 Rust / 系统 API，独立进程不等于沙箱。Stop 先请求正常退出，超时后终止子进程。

`Viewport preview` 是原有 Play scene 的编辑器内入口，只执行编辑器自身注册的行为；若项目类型缺失，会显示跳过提示。动画动作仍按 Startup / actions 配置启用。项目主机使用活动场景相机，没有活动相机时使用本次请求携带的编辑器相机后备值。

可以生成真实测试工程：

```powershell
$env:CARGO_INCREMENTAL = '0'
cargo run -j 1 -p myth_editor --example behavior_project
```

通过 **Open project folder...** 打开 `target/behavior-project` 后 Build / Play，修改模板中的旋转逻辑再重建检查效果。完整验收流程、schema 与生命周期见[行为组件指南](../../docs/behavior-components.md)；项目布局与构建配置见[项目目录指南](../../docs/editor-projects.md)。

## 视口与快捷键

| 操作 | 输入 |
| --- | --- |
| 选择对象 | 在视口中左键点击，或在场景树中选择 |
| 环绕观察 | 在 Gizmo 以外左键拖动；也保留 `Alt` + 左键拖动 |
| 平移视图 | 中键或右键拖动 |
| 缩放视图 | 鼠标滚轮 |
| 聚焦选中对象 | `F`，或 `Frame selected` |
| 移动 / 旋转 / 缩放 Gizmo | `W` / `E` / `R`，或视口左上图标 |
| 切换操作坐标系 | 视口工具栏 `Local` / `World` |
| 新建 / 打开 | `Ctrl+N` / `Ctrl+O` |
| 保存 / 另存为 | `Ctrl+S` / `Ctrl+Shift+S` |
| 撤销 | `Ctrl+Z` |
| 重做 | `Ctrl+Shift+Z` 或 `Ctrl+Y` |
| 复制所选子树 | `Ctrl+D` |
| 删除所选子树 | `Delete` |

W/E/R/F 仅在编辑状态且鼠标位于视口时生效。在文本输入框中编辑时，文字输入优先；Ctrl+S、Undo/Redo 等全局操作仍可在时间轴获得焦点时使用。

左键按下时优先操作 Gizmo；其它区域的短点击在松开时选择对象，超过拖动阈值后环绕编辑器相机。拖动结束不会额外改变选择，`Alt` 可显式绕过 Gizmo 进入环绕。始于面板或视口外的按压不会中途变为视口操作；Escape、失焦和输入接管会取消未完成的手势。

视口右上相机菜单可开关地面 `Grid`、选中框、`Cameras` 和 `Lights`。相机、灯光图标可用于选择对应节点；选中后显示该组件的视锥或方向／范围参考。Grid 和相机／灯光辅助线使用场景不透明深度判断遮挡；选中框和变换手柄继续置顶显示。辅助显示偏好保存在 `.myth-editor/project.json`，不修改场景；Play 和材质预览暂时隐藏编辑辅助线，返回编辑后恢复偏好。

选中场景相机后，在相机菜单勾选 `Camera motion path` 可查看该相机的动画路径，绿色为起点、橙色为终点。只有一个相关 action 时自动选择；有多个时通过 `Selected camera path` 明确指定。路径包含相机及父节点的 TRS 动画，按引擎插值规则采样；Step 跳变不连接虚假的移动线。它按所选 action 的 clip 时间、完整权重单独观察，不合成其它动作，不套用启动速度／循环，也不执行 SceneLogic。曲线路径最多显示 257 个采样点及 128 个关键帧标记，是有限精度的观察参考，不会改写动画。

## 场景相机与镜头

`Viewport preview` 默认通过活动场景相机预览。视口右上相机菜单可以切换编辑器相机、活动场景相机或某个指定镜头；运行时使用相机实际的世界变换，因此动画或 SceneLogic 对镜头的修改也会显示。没有可用相机时会提示并回退到编辑器相机。Stop 返回编辑器视角，保留原导航姿态。

选中相机后，在 Inspector 设置透视/正交投影、FOV/正交尺寸、宽高比与裁剪距离，并用 `Use as scene camera` 指定活动镜头。`Look through selected` 直接查看该镜头；`Align camera to editor view` 将选中相机对齐到当前编辑器视角，保留镜头参数，形成一次可撤销编辑。父节点的变换会参与局部姿态计算，无法用有效 TRS 表达时显示错误并保留原数据。

编辑器视图右下的 **Camera monitor** 实时显示活动场景相机，也可在面板中选择指定镜头。保留主视口的自由导航，通过 Gizmo 移动物体、相机或灯光时可以同时观察构图；动画制作模式下显示当前采样姿态。监视器按所选相机的宽高比留黑，使用该镜头的 AA 与场景渲染设置，不修改相机姿态、活动镜头、文档或撤销历史，也不会额外推进动画或执行 SceneLogic。

点击监视器的 `×` 隐藏，从视口右上相机菜单勾选 `Camera monitor` 恢复。鼠标位于监视器图像或控件上时，主视口不会同时拾取、环绕或缩放。进入 Play、材质预览或主视口场景相机视图时暂时隐藏；过小的主视口也会暂时省略监视器。不存在有效目标相机时显示提示，不用其它相机替代。

监视器在同一 GPU 上维护独立视图，需要额外的渲染时间与显存；无需同时取景时可以将其关闭。

当前含 Morph 网格的场景会在监视器中逐帧重置时域历史，以保护主视口的 Morph 运动数据；此时监视器无法累积 TAA 历史，主视口不受影响。

透视相机当前使用无限远投影。`Finite lighting depth range` 开启后可以编辑 `Lighting far`，控制聚类灯光深度范围和方向光阴影覆盖；取消后使用引擎自动照明深度范围。该值沿用场景相机的 `far` 字段保存，支持 Undo/Redo 和两种预览；几何体及 Gaussian 仍保持无限远裁剪。正交相机支持近、远裁剪。有限远透视需要同步完善视锥剔除及 TAA、SSR、SSGI 等深度重建，作为后续独立渲染节点处理。

`Camera aspect` 按镜头宽高比留黑，`Fit viewport` 临时适配当前面板；两者都不改写保存的镜头参数。编辑状态下查看场景镜头时不进行视口导航、拾取或 Gizmo 编辑；切回 `Editor camera` 可继续操作。播放状态下，装有 Orbit 的场景镜头支持鼠标导航。场景镜头预览支持 MSAA/FXAA/TAA；预览相机独立维护逐帧抖动和历史，切换镜头、调整镜头参数或视口大小时重置历史，不修改作者相机。

## 编辑、撤销与预览

编辑会话维护原始场景文档，并最多保留 64 次撤销历史。连续的属性拖动会合并为一次编辑操作。窗口中的 `*` 和底部 `Unsaved changes` 表示存在尚未保存的修改；新建、打开场景或关闭窗口时会提示处理这些修改。

材质/纹理、动画启动配置和 SceneLogic 的草稿需先 Apply；每次 Apply 产生一条独立撤销事务。未应用草稿会在状态栏提示，保存、预览、撤销及切换场景等操作要求先 Apply 或恢复草稿，避免修改被遗漏。面板切换保留草稿；草稿本身不属于场景文件。对象 Inspector 的基础参数仍即时生效。

`Viewport preview` 使用独立的内存场景执行动画与已注册行为；`Play project` 使用临时快照与独立进程。原始编辑文档保留不变，Stop 后运行时变化不会自动应用回文档。编辑器的导航相机与场景相机分离，保存时不会把编辑器相机加入场景。

撤销目前采用文档快照，不是适用于超大场景的细粒度命令系统。复制、删除会检查场景引用；涉及骨骼、动画目标、行为等复杂引用的操作可能被明确拒绝，错误会显示在状态区域。当前不承诺对任意关联子树自动重映射全部引用。

## 保存与资源

保存采用已有的 Scene IO 流程：用编辑文档实例化场景，再调用 `LoadedScene::save_to_file`。支持的原生几何和图片资源沿用 Scene IO 的侧车文件机制；外部 glTF、GLB、纹理或 HDR 等源文件保持原样，场景文件保存资源引用和作者修改的参数。

动画密集采样默认保存为 `<场景文件名>.assets/<内容摘要>.myth-animation`。JSON 保留片段、事件、轨道描述和绑定，64 MiB 上限只针对描述文件。二进制保存原始 f32 时间、TRS/Morph 值及 CubicSpline 切线，不进行量化或关键帧简化；每个文件及单个解码片段限制为 512 MiB，全场景解码动画预算为 1 GiB。加载时校验版本、长度、偏移和内容摘要。内存文档和 Undo 仍持有完整动画，因此这项优化主要减少磁盘 JSON 及重复基线，尚未消除大型场景的内存快照成本。

正式保存、另存为和恢复快照都会生成各自引用的原生动画文件。先写不可变内容文件，再原子更新 JSON；失败保留原描述文件。重复内容复用文件，恢复清理会识别并保护仍被引用的载荷。Project 的依赖列表可检查已保存动画文件，下一次成功保存会从内存中的作者动画重新生成它们。

另存为会根据目标位置调整资源引用。它不是资源打包：仅复制场景 JSON 不足以迁移依赖外部文件的完整场景。原生资源文件也需要随场景保留。具体能力及边界见[场景 IO 用户指南](../../docs/zh/guide/scene-io.md)。

文件加载、导入和运行时重建在后台执行，失败时显示错误并保留当前场景。项目扫描与恢复写入使用独立后台任务。保存及恢复快照仍会重新实例化文档资源；大模型和较多外部资源可能增加耗时。共享缓存与增量写入是后续优化方向。

## 已支持数据与当前边界

编辑器可以加载和保留 Scene IO 支持的骨骼、蒙皮、Morph、动画、world-marker 等数据。动画、Morph 和蒙皮已有上述面板；Gaussian 具有 LOD、原生表面照明与阴影、径向/网格显现及点显示参数面板，修改支持即时预览和撤销。Memory Grove 行为负责的属性会提示到 SceneLogic 调整，禁用该行为后可制作静态 Gaussian 表面。world-marker 仍由 Scene IO 保留，尚无专用制作工具。能够往返保存某种数据，不代表界面已经提供完整制作能力。

自定义材质仍需要编辑器实际注册其 codec 才能加载。行为允许编辑时保留未知实现，按稳定实例 ID 往返保存；项目原生行为由独立宿主注册并严格执行，编辑器内预览会提示跳过。默认 Scene IO 注册表为空。普通编辑器行为目录包含 DayNightCycle、Rotator、FollowCamera 和 Orbit camera；`demo_support` 为已有演示及旧 GPU 场景提供显式 codec 与渲染兼容，App 通过通用 `PreviewRenderExtension` 接口调用，专用模式不进入常规创作 UI。

当前尚未提供：

- 运行时跨场景切换、项目全局状态、原生热重载、脚本 VM 和宿主画面嵌入编辑器。
- Prefab、子场景、跨场景复制与复杂引用的通用重映射。
- CubicSpline 图形切线/曲线手柄、自动录制、骨骼编辑、Morph 目标制作和可视化行为编排；已有 Cubic 数值切线编辑。
- 独立镜头后处理覆盖、其余项目级 RendererSettings 持久化与适配器能力驱动的渲染选项；当前已保存各向异性过滤和编辑器相机偏好。
- 自定义 Shader 编辑器或自动生成的自定义材质 Inspector。
- 未应用草稿的恢复、加载失败场景的缺失资源占位。
- 持久化资源数据库、歧义来源身份的人工匹配、跨场景共享缓存、依赖打包及通用 GLB 导出。

## 代码结构

[`src/lib.rs`](src/lib.rs) 按制作职责公开以下模块，面板与操作规则归入各自领域。

| 模块 | 职责 |
| --- | --- |
| [`app`](src/app/mod.rs) | 引擎生命周期、命令协调、后台任务、文件操作与预览切换 |
| [`ui`](src/ui/mod.rs) | 工作区布局、菜单、层级树、通用 Inspector、界面状态与操作请求 |
| [`scene`](src/scene/mod.rs) | 场景文档会话、选择与撤销历史、加载保存、运行时同步与恢复 |
| [`project`](src/project/mod.rs) | 工程场景清单、资源诊断、工作区偏好、Rust 构建与独立宿主 |
| [`assets`](src/assets/mod.rs) | 内容库、来源重新导入、Gaussian 导入与编辑、材质和 SSS 资产 |
| [`authoring`](src/authoring/mod.rs) | 与模型无关的能力目录、类型化编辑、分页查询和候选文档验证 |
| [`agent`](src/agent/mod.rs) | OpenAI 兼容服务、工具调用循环、视口图像编码与 Assistant 面板 |
| [`animation`](src/animation/mod.rs) | 动画配置、制作姿态、录帧、时间轴、关键帧事务与隔离预览 |
| [`behavior`](src/behavior/mod.rs) | SceneLogic 实例与 schema 表单、Rust 源文件生成、定位、只读查看和外部编辑入口 |
| [`viewport`](src/viewport/mod.rs) | 导航、拾取、Gizmo、镜头与编辑器相机设置、工具和输入路由 |
| [`demo_support`](src/demo_support/mod.rs) | 演示场景与模板、已有示例组件的 codec 和渲染兼容、代码工厂 |

`app` 与 `ui` 的内部文件按协调流程和面板职责拆分；外部使用 `myth_editor::app::EditorApp`、`myth_editor::ui::UiState` 等模块入口。原先平铺的 Rust 路径已迁入职责域，例如 `myth_editor::session` 改为 `myth_editor::scene::session`；旧根路径不保留 `pub use` 别名。

编辑器依赖引擎、Scene IO、[`myth_project`](../../crates/myth_project/Cargo.toml) 和 [`myth_preview`](crates/preview/README.md)；引擎 crate 不反向依赖编辑器。`myth_project` 保留为独立项目格式库；预览 SDK `myth_preview` 位于 `demo_apps/editor/crates/preview`，由编辑器工具链维护，crate 名和协议不变。Grid/Volume 代码示例存放在本应用的 [`crates/gpu_lights`](crates/gpu_lights/README.md)，包名为 `myth_editor_gpu_lights`，设置 `publish = false`，不属于引擎 SDK。目录与 Rust 包名调整不改变场景格式、组件 type ID 或用户项目的 `code/src` 布局。
