# 项目、多场景与可编程脚本设计

状态：M6a 工程清单与多场景编辑基础于 2026-09-14 接入代码；脚本 VM、执行阶段扩展与项目运行器仍为后续设计。本文区分本次实现的内容组织能力与后续运行调度，不以启动场景字段代表已经实现 Play Project。

建议顺序：工程文件与多场景管理 → 单场景脚本 → 项目运行与场景切换 → 热重载和更高级的制作工具。脚本应扩展现有原生 SceneLogic；项目负责内容组织和运行入口。

## 当前基础与缺口

| 当前实现 | 已有能力 | 需要补充 |
| --- | --- | --- |
| `myth_scene::SceneLogic` | `update(&mut Scene, &Input, dt)`，支持 Rust 类型和闭包 | 可编程源文件、实例身份、生命周期、参数 schema、错误诊断 |
| `BehaviorDocument` / codec | 稳定类型/版本、参数、可选状态、显式节点/资产引用 | 脚本模块引用、实例 ID、启用状态、项目引用 |
| `SceneManager` | 运行时 Scene 容器、活动句柄、创建/删除/切换活动项 | 文件清单、持久 SceneId、异步加载与完整资源上下文安装 |
| `myth_project` / `.myth-project.json` | 独立版本、持久 ProjectId/SceneId、场景目录、启动项和共享过滤配置 | 脚本模块、项目运行器、可移植打包 |
| `.myth-editor/project.json` | 恢复策略、编辑器相机、按工程记录的最近场景、旧目录模式过滤偏好 | 更多工作区布局偏好 |
| Project 面板 | 工程清单操作、场景切换、目录扫描、依赖诊断和重定位 | 运行时场景调度、多标签与场景叠加 |

当前没有 `SceneLogicContext`。`Scene::update` 的实际顺序为 SceneLogic → AnimationMixer → prepare_render；动画可能覆盖脚本对同一 TRS 的写入。`Engine::update` 只更新活动场景。这些约束需要在脚本 SDK 和调度中明确处理。

相关源码：[SceneLogic 与更新顺序](../crates/myth_scene/src/scene.rs)、[SceneManager](../crates/myth_assets/src/manager.rs)、[行为持久化](../crates/myth_scene_io/src/behavior.rs)、[LoadedScene](../crates/myth_scene_io/src/runtime.rs)、[编辑器偏好](../demo_apps/editor/src/project_config.rs)。

## 项目、场景、工作区分开

**项目**是内容清单和运行入口，包括稳定 ProjectId、场景目录、启动 SceneId、共享渲染配置，后续再加入脚本模块与项目入口逻辑。项目清单使用自己的版本号，不复用 Scene IO 的版本号。

**场景**继续保存节点、相机、灯光、环境、材质、动画和行为。Portrait 的 Cinematic、Studio、Daylight 可成为同一项目的三个独立场景，共享 GLB/HDR/LUT 来源，各自保存灯光与镜头覆盖。后续若需要同时更新三者的结构，可再设计 Scene Variant/Prefab 的继承覆盖关系；第一版不必引入。

**编辑器工作区**保留 `.myth-editor/`：当前保存导航相机/AA 覆盖、最近打开场景和恢复策略，面板布局持久化后续扩展。正式工程的各向异性过滤读取清单；旧目录模式继续读取原偏好，新建工程承接当前设置。编辑器相机姿态不会变成场景相机姿态。

文件结构示意；`assets/` 可以自行组织，普通保存不会自动把外部资源复制到这里：

```text
PortraitProject/
  portrait.myth-project.json
  scenes/
    cinematic.mythscene
    studio.mythscene
    daylight.mythscene
  assets/
    models/
    environments/
    luts/
  scripts/                    # 脚本阶段加入
  .myth-editor/               # 本机工作区，不是项目定义
```

最小清单示意；示例 ID 是便于阅读的占位值，实际创建使用持久唯一 ID：

```json
{
  "schema_version": 1,
  "project_id": "portrait-project-id",
  "name": "Portrait",
  "startup_scene": "portrait-cinematic-id",
  "scenes": [
    { "id": "portrait-cinematic-id", "name": "Cinematic", "path": "scenes/cinematic.mythscene" },
    { "id": "portrait-studio-id", "name": "Studio", "path": "scenes/studio.mythscene" },
    { "id": "portrait-daylight-id", "name": "Daylight", "path": "scenes/daylight.mythscene" }
  ],
  "renderer": { "anisotropy_clamp": 4 }
}
```

M6a 提供 New/Open/Save Project，场景新建、加入、重命名、复制、从清单移除及启动场景选择；从清单移除不删除场景文件。一次编辑一个场景，沿用未保存修改保护；项目清单与当前场景分别维护修改状态。`Save project` 只保存清单，`Save` / Ctrl+S 保存当前场景并提交当前待保存的清单修改；新建/加入/复制场景及场景 Save As 同样在目标场景准备成功后提交清单。

打开工程时优先恢复工作区记住的有效 SceneId，否则打开启动场景。空工程可以继续新建或加入场景。`Play scene` 仍只预览当前编辑场景；启动项不是这一按钮的运行目标，Play Project 与运行时切换留给 M6c。`Create Portrait project...` 生成 Cinematic、Studio、Daylight 三个普通可编辑场景，并复用原 Showcase 参数代码与资源来源。

### 身份、路径与保存

- ProjectId、SceneId 和后续 ScriptId 持久保存；重命名或搬移保持 ID，复制为新场景分配新 ID。`SceneHandle`、`Scene::id()`、NodeHandle 和注册表槽位只属于某次运行。
- NodeId / AssetId 当前只在单份 SceneDocument 内有意义。项目层引用必须带所属 SceneId；初版跨场景通信使用事件和纯数据，不保存另一场景的运行时句柄。
- 清单中的场景路径相对清单所在目录；**场景里的资源 URI 继续相对场景文件目录**。不能加入工程后就改成从工程根目录解析。
- 清单内场景限定在工程目录内，校验重复 ID、重复文件、路径逃逸和无效启动项。项目之外的现有场景可独立打开，或通过明确的加入/复制流程带入项目。
- 外部模型、HDR、LUT 沿用现有来源政策，跨盘引用可以保留绝对路径。普通保存不复制或改写它们；可移植打包单独实现。
- “保存当前场景到新位置”和“复制为新场景”在 UI 上区分。场景 Save As 保持 SceneId 并改变条目路径，Duplicate active 为当前作者内容分配新 SceneId；两者都保留源场景文件。先完成目标场景和原生侧文件保存、URI 重定位，再原子更新清单；清单提交失败时保留旧条目和打开状态，产生的新文件会报告为未加入项目的文件。
- 项目 Save As 应提供明确的工程复制/依赖处理规则。第一阶段仅保存原位置清单，不提供语义不完整的“复制一个清单到任意目录”。

加入脚本后，同工程复制场景继续引用既有脚本和其他场景；复制操作明确标注并重映射指向原 SceneId 的自引用到新 SceneId。跨工程复制带 project_refs 的场景需要显式依赖导入和引用映射，不能按文件同名、显示名或未经核对的 ID 自动绑定。第一版未提供依赖映射时拒绝直接加入可运行清单，仍可独立查看文档和诊断缺失引用。

共享源文件不等于共享可变运行时状态。三个 Portrait 场景可以引用同一 GLB，但各自的材质覆盖、SSS 和脚本变量应独立。第一版保持隔离加载，后续再共享不可变源缓存；共享可变资产需要实例化或 copy-on-write 语义。

## 脚本机制

### 原生逻辑与脚本适配器

保留现有 Rust SceneLogic，用于内置逻辑、重计算和引擎扩展；新增通用 `ScriptLogic`，供用户编写模型控制、镜头跟随、灯光变化和场景流程。GPU pass、定制渲染管线等仍由原生扩展提供，脚本调用其参数/API。

拟设 `myth_script`，负责 VM、模块加载、编译缓存、宿主 API、运行实例和 codec。它可以依赖 `myth_scene_io` 提供适配器；`myth_scene` 与 `myth_scene_io` 不反向依赖某个脚本语言。工程模型已放入小型 `myth_project`，不依赖 GPU 或场景加载器，可由编辑器和运行应用共同使用；编辑器 UI 留在 `demo_apps/editor`。

当前 BehaviorRegistry 对同一种 Rust Logic 类型只允许一个注册 ID。因此使用一个通用 codec（例如 `myth.script.rhai`），每个文件是一个模块，多次使用产生多个独立实例，不为每份脚本文件重复注册 Rust 类型。

### 第一候选语言：Rhai，先做小型验证

倾向先用 Rhai 验证，因为本项目以 Rust 为主；其 `sync` 特性可让 Engine/Scope/AST 满足现有 SceneLogic 的 `Send + Sync` 约束，也支持 WASM 构建。这是基于集成边界的初步选择，尚未引入依赖或固定 SDK。[Rhai 特性说明](https://rhai.rs/book/start/features.html)、[WASM 支持](https://rhai.rs/book/start/builds/wasm.html)。

初始候选配置使用 `sync + no_closure`，不暴露共享可变 userdata。Rhai 的 sync 闭包捕获值具有共享锁语义，重入访问可能阻塞，操作数预算不能打断锁等待；语言验证须包括此类输入的拒绝。需要闭包能力时，再单独设计状态和重入边界。[Rhai 闭包约束](https://rhai.rs/book/language/fn-closure.html)。

Lua 是另一候选，尤其适合希望使用协程表达剧情等待/顺序流程的场景；官方语言提供 coroutine。若选择它，需要同时验证 Rust 绑定的线程约束与桌面/Web 构建。[Lua 协程](https://www.lua.org/manual/5.4/manual.html#2.6)。第一版只实现一种后端，模块和稳定引用模型保持独立。

验证内容包括：桌面与浏览器运行同一脚本、现有线程约束、函数调用和参数绑定、编译行列错误、无限循环中断、稳定引用恢复，以及实际帧成本。Rhai 在 WASM 中的文件/模块加载受限，因此源文件由项目资源加载器提供，不能依赖 VM 直接访问文件系统。

### 模块与实例持久化

项目脚本模块记录稳定 ScriptId、源码路径、语言/宿主 API 版本和参数 schema。编译产物按源码及依赖内容摘要缓存；不把 VM 字节码或 AST 作为场景存档格式。源码是项目内可编辑文本文件，场景保存不会覆盖它。

场景脚本实例需要稳定 BehaviorInstanceId、ScriptId、enabled、执行阶段与阶段内顺序、作者参数以及声明引用；一份源码可以用于多对象、多场景，各实例有独立运行状态。首版先支持场景级行为和明确的 target 节点引用；对象附着脚本需另定义 owner 销毁语义，再提供“Add Script”组件式体验。

现有 BehaviorDocument 尚无实例 ID、enabled 或项目引用。建议演进通用行为描述：保留 params/state/node_refs/asset_refs，新增兼容默认值的实例字段及类型化 project_refs，至少区分 ScriptId 与目标 SceneId。脚本引用必须参与项目依赖验证、重命名/移动、清单维护和后续打包，不能仅将文件路径藏在 params 的任意字符串里。新场景格式需版本迁移，并在写盘时固定旧行为分配的实例 ID。

依赖项目脚本的场景由宿主提供项目解析上下文。缺上下文或缺源码时保留文档并报告依赖，Play 不静默跳过行为。原生/无脚本场景继续支持独立加载；未来导出独立场景包时显式携带脚本依赖。

参数 schema 首版采用模块描述中的静态 JSON 元数据，支持 bool、整数/浮点、枚举、向量/颜色和节点/资产/场景引用，包含默认值、范围和单位。Inspector 据此生成表单，不需要为了显示属性而执行脚本。后续再增加注解语法和更好的语言工具。

### 生命周期、动画顺序与状态

编辑状态只读取源码、校验和编译，不执行模块顶层副作用或生命周期。codec restore 只构造实例，因为编辑场景同样调用 instantiate。Play/Stop 由运行会话显式启动和销毁实例。

Rhai 的 Full 优化可在编译时调用具有常量参数的宿主函数，因此编辑态编译使用没有副作用宿主函数的独立 Engine，并限定 Simple/None 优化。不能仅凭调用 compile 而不是 eval 就认定没有执行副作用。[编译期副作用](https://rhai.rs/book/engine/optimize/side-effects.html)。

本次保持原生 SceneLogic → 动画 → prepare_render 的既有执行顺序。把全部逻辑移到动画之后在技术上可行，但逻辑本帧发出的 play/stop/seek/速度/权重修改要到下一次动画求值才反映到姿态；同一 TRS 的最终写入者也从动画变成逻辑。仅交换两个循环还不能让相机读到本帧目标的缓存世界矩阵。因此不以全局调换顺序替代明确的依赖关系。

M6b 倾向提供 `on_start`、一个 `on_update`、`on_event`、`on_stop`，并为每个实例声明 `BeforeAnimation` 或 `AfterAnimation` 阶段。动画控制选择前阶段，跟随动画目标的镜头和最终姿态修正选择后阶段；不要求每个脚本同时编写 update 与 late_update。底层仍保留动画前后的两个调度位置。它们均不是当前已有 API；第一版不引入协程恢复、任意脚本时间轴回放或网络同步。

```text
输入 / 已排队事件
  → BeforeAnimation 实例的 update（旧原生逻辑保持此默认值）
  → 提交该阶段有效命令
  → 动画求值
  → 更新世界矩阵
  → AfterAnimation 实例的 update（例如跟随已动画化目标的相机）
  → 提交命令 / prepare_render
  → 宿主帧边界处理场景切换完成事件
```

具体 trait 方法与脚本元数据签名在 M6b 确定；旧行为缺省为 BeforeAnimation，阶段内保持文档顺序，作者选择的阶段必须持久化。多个实例写同一属性按顺序处理并可诊断。单个实例需要同时控制动画和修正姿态时，可先分成协作实例；是否再加入第二个可选回调由实际案例决定。

阶段间先刷新世界矩阵，帧末再刷新最终世界矩阵、蒙皮与 Morph 等派生数据；世界空间修改必须使用有效父变换，拒绝无法表达的 TRS。同阶段前一个实例修改父节点后，后一个实例的世界查询也需要明确定义刷新时点，不能直接暴露过期缓存。矩阵刷新还需保留模拟/渲染历史的正确边界。后阶段动画事件可读取当前求值结果；不要用重复 `mixer.update(0)` 模拟命令提交，因为它会重新清空事件并求值姿态。

普通场景保存仅保存作者配置和初始状态；Play 中的变量、变换和材质修改随 Stop 丢弃。游戏存档/checkpoint 是另一项显式能力，只保存脚本声明的可序列化状态和版本，不保存 VM 堆、闭包、协程栈或引擎句柄。当前动画 Seek 继续只求值动画；脚本运行仅随 Play/Step 推进。

### 宿主 API 与错误边界

第一版开放稳定节点引用的 TRS、相机、灯光强度/颜色、已有材质参数、动画动作控制、输入、时间和日志。通过既有 Scene 编辑接口提交变更，维护 dirty 标记和渲染缓存；不把 `&mut Scene`、资产仓库或 GPU handle 暴露为任意可写对象。

回调读取已声明对象的视图，写入暂存在命令队列和局部覆盖中；成功返回后校验并提交。一个回调失败则丢弃该回调尚未提交的状态和命令、停用该实例并显示文件/行列/实例/调用栈，保留其他实例。错误不是整个帧的回滚。构建、打开或编译错误不丢失作者文档；首版在 Play 前完整预检失败时整体拒绝启动。

上述回调隔离要求运行状态是宿主管理的有界值数据，回调用独立副本或覆盖层；浅复制 Scope/共享 Dynamic 不构成回滚。首版不允许跨回调保存闭包、宿主句柄或任意共享可变对象。命令整批完成验证后才提交，提交过程不得再调用脚本或进行可能失败的资源 I/O，避免只应用一半。原生扩展若不能提供此契约，不进入首版事务 API。

需要配置执行操作数、调用深度、字符串/集合大小和输出频率限制，防止用户误写循环冻结编辑器。Rhai 的操作计数可以限制脚本求值，但不等于实际耗时预算；宿主函数自身也须有界，加载和场景切换不能在回调里阻塞等待。保持检查开启。[Rhai 操作数限制](https://rhai.rs/book/safety/max-operations.html)。

第一版不开放任意文件、网络、系统命令或原生库调用；资源访问通过声明依赖的宿主接口。工程导入/浏览不会自动执行代码，进入 Play 才运行项目脚本。后续扩展能力时单独定义宿主权限，不依赖“脚本语言天然安全”的假设。

编辑器首版提供新建模板、外部编辑器打开、保存后重新编译、行列错误跳转、日志和参数/引用表单。先支持停止后重新运行；运行中热重载后续采用“候选编译成功再替换”，状态显式迁移或重置，失败保留旧运行模块。

## 项目运行与场景切换

本节为 M6c 设计，M6a 没有引入 ProjectRunner 或 Play Project。

`ProjectRunner` 管理启动场景、项目级逻辑、加载任务和活动运行场景。项目级逻辑在 Play Project 期间驻留，适合剧情流程和全局变量；场景级实例随场景进入/退出创建销毁。Play Scene 只运行当前场景；Stop 销毁模拟会话并回到作者状态。

脚本 API 示意：`ctx.request_scene("next_scene")`，其中 `next_scene` 是 Inspector 绑定的稳定 SceneId 槽名。它只发出请求。宿主在帧边界异步加载候选目标及资源、校验脚本；目标进入回调在隔离候选上成功完成后，再退出旧场景、整体安装候选并发布就绪事件、重置相机历史。失败则保留当前场景并发送失败事件。候选初始化对项目全局变量、事件和后续切换请求的改动同样缓冲，失败一并丢弃；旧场景退出回调的错误仅作清理诊断，不让已准备好的切换悬置。

首版一次只更新一个活动场景；未激活的场景不自动运行。加载期间合并相同目标请求，其他请求返回 Busy；显式取消后可开始新请求，过时任务结果不得覆盖当前会话。持久全局变量属于项目运行状态，跨场景节点通过事件或重新解析引用访问。叠加场景、预加载池和流式关卡以后扩展。

**必须同时切换正确的资产上下文。** 当前 LoadedScene 持有 Scene、AssetServer、SceneBindings，instantiate 每次新建 AssetServer；不能只取出 Scene 交给 SceneManager 后继续使用 engine.assets。建议先定义运行场景记录，保留整个加载结果；集成 SceneManager 时添加安装/取出接口，Scene 由 manager 唯一拥有，其配套资产、bindings 和生命周期状态按同一 SceneHandle 管理。提交时原子更新两者，避免两个结构同时拥有或复制一份运行 Scene。

这项集成由宿主负责，SceneLogic 不直接取得 SceneManager 的可变访问。共享资产池优化在隔离切换验收后再做，避免某个播放场景的材质或 SSS 修改污染编辑场景。

## 实施与验收

| 阶段 | 交付与验收 |
| --- | --- |
| M6a 工程基础（已接入代码） | 一个 Portrait 工程含三份场景；新建/加入/重命名/复制/移除/设启动场景，保存重开；源资源共享但光照独立；旧独立场景可用，路径重定位和写盘失败保留原状态 |
| M6b 脚本基础（后续） | 完成语言小型验证；ScriptLogic codec、模块/实例/静态参数表单、稳定引用和诊断；转台、灯光变化、AfterAnimation 跟随相机及 BeforeAnimation 当帧控制；Play/Stop/Save/Open、编译错误、无限循环及丢失目标回归 |
| M6c 工程运行 | Play Project 从启动场景运行，工程脚本按键或定时切换 Portrait 三种光照；正确资产上下文、生命周期和全局状态；失败/重复/取消请求保护，Stop 回到作者场景 |
| M6d 制作增强 | 安全热重载、状态迁移、对象附着脚本、事件轨和更完善的编辑工具；再评估不可变资源缓存与 Scene Variant |

这三个核心阶段分别解决“内容在哪里”“行为如何编写”“运行如何组织”。先让一个真实多场景 Portrait 工程贯通，再用 Lantern Court 的动态灯光/材质验证脚本 API；Gaussian Reveal 和 GPU 光注入继续通过原生扩展加参数接口接入。

## Showcase 目录约定

场景专属代码位于 `demo_apps/showcase/scenes/<name>/`：`main.rs` 负责应用入口与交互，`rig.rs` 负责镜头、灯光、材质和预设，已有 `capture.rs` 的场景保留自己的捕获适配。`src/runtime.rs` 仅承载共用运行辅助，`src/lib.rs` 导出需要复用的场景模块。

Portrait 已迁至 `scenes/portrait/rig.rs`，与 Orrery 一样由 `src/lib.rs` 使用路径声明导出，公共名称仍为 `showcase::portrait`。编辑器和原示例复用同一个 rig，代码整理不改变现有场景文件或预设参数。
