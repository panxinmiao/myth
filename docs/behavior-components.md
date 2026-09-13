# 行为组件与项目 Rust 运行指南

Myth 的行为现在可以附着在场景或节点上，在动画前后选择执行阶段，并通过场景文件保存。自定义逻辑写在工程的 Rust 文件中，由独立项目宿主编译和运行；编辑器负责制作数据与控制宿主。

## 三种预览用途

| 入口 | 执行内容 | 画面与保存 |
| --- | --- | --- |
| Animation / 姿态制作、Seek | 所选动画采样 | 编辑器视口；不调用行为 |
| 顶栏 `Viewport preview` | 动画和编辑器已注册的行为 | 编辑器视口；项目缺失实现会明确提示并跳过 |
| 顶栏 `Play project` | 项目宿主已注册的全部场景行为与动画 | 独立窗口；严格预检，缺失类型或不匹配版本会阻止启动 |

Play project 运行**当前正在编辑的场景**，包括已 Apply、但还没有保存到磁盘的作者修改。它暂时不按工程的 startup_scene 执行多场景流程。运行使用独立快照，Stop 后不会将运行时变换、时钟或材质修改自动应用回作者文档。

## 从空工程到可编程行为

1. 新建或打开工程，在场景中准备 Box 和活动场景相机。
2. 打开顶栏 **Run settings**。创建新代码时核对 **Myth SDK root**，它应包含 `crates/myth_preview/Cargo.toml`。
3. 点击 **Create Rust project template**。它生成 `code/Cargo.toml`、`code/src/main.rs` 和 `code/src/behaviors.rs`；若 `code/` 已存在则拒绝覆盖。配置加入当前工程后，保存工程清单以保留设置。
4. 点击 **Build / refresh behaviors**，等待构建成功与目录刷新。在 SceneLogic 的 **Add behavior** 中选择 **Project Spinner**，指定 Box 为 owner，然后 **Add instance**。
5. 编辑 Speed、Enabled、执行阶段等属性，点击 **Apply**。模板的 Speed 使用弧度/秒；内置 Rotator 使用角度/秒，两者标签不同。
6. 点击 **Play project**。在独立窗口观察 Box 旋转，使用 **Pause project**、**Step project**、**Resume project**、**Stop project**。Step 仅在暂停时推进 `1/60 s`。
7. 用文本编辑器修改 `code/src/behaviors.rs`，停止旧宿主，再 Build / Play。只需重建项目程序，无需重启 Myth Editor；目前没有运行中热重载。
8. 保存场景和工程，重新打开。行为的 id、owner、参数和阶段应保留。首次打开不会自动编译或执行项目代码；需要再次 Build 刷新项目类型目录，再运行。

可生成带 `project.spinner` 的验收工程：

```powershell
$env:CARGO_INCREMENTAL = '0'
cargo run -j 1 -p myth_editor --example behavior_project
```

默认输出 `target/behavior-project/behavior.myth-project.json`；参数 `-- "D:/MyBehaviorProject"` 可指定目录。已存在的清单不会被模板覆盖。打开工程后按上述 Build / Play 流程验证。

### 绑定已有 Rust 工程

在 Run settings 填写工程内的 Cargo manifest 路径、Package 和 Binary，点击 **Apply build configuration**，再保存工程。对应可选清单字段为：

```json
"rust": {
  "manifest": "code/Cargo.toml",
  "package": "myth_project_host",
  "bin": "myth_project_host"
}
```

manifest 相对工程清单目录，必须留在工程内；程序需实现 `myth_preview::run(registries)` 的协议。Package / Binary 是 Cargo 目标名称，不能填整段命令。

模板使用 Myth SDK 的本地 `path` 依赖，并生成独立 Cargo workspace。更换 SDK 或把工程移到另一台机器后，应修改 `code/Cargo.toml` 中的依赖路径。普通场景保存不会复制 SDK、Rust 源码或外部资源。

Build 会运行 Cargo，然后启动构建出的程序执行 `--describe`，导出类型目录。编辑器读取的是 JSON 元数据，并未将项目 Rust 类型装入自身进程。`--describe` 按协议不加载场景或执行生命周期；它仍会在独立进程执行项目 main / 注册代码。打开工程不触发这些操作。

宿主的 stdout 用于类型目录与控制协议。项目日志请使用 stderr（例如 `eprintln!`），避免在 main / 注册函数中用 `println!` 混入类型目录。构建产物和播放快照位于工程的 `.myth-editor/`，应加入项目版本控制的忽略列表。

## SceneLogic 制作界面

SceneLogic 可显示全部实例，或过滤与所选节点关联的实例。列表以稳定 id 关联草稿，重排不使草稿指向另一实例。

- **Owner** 决定组件属于整个场景还是某个节点；它与跟随目标、太阳/月亮等引用不同。
- **Enabled** 决定是否参加模拟。禁用实例仍可编辑、复制和保存。
- **Phase** 选择动画前或动画后；**Move earlier / Move later** 调整同阶段内的执行顺序。
- **Duplicate** 创建新实例 id；**Remove** 删除该实例，均支持撤销。
- 类型描述生成常见参数和引用表单；Day / Night Cycle 还保留时钟、天空与方向光的专用编辑。
- 表单和 JSON 草稿需要 **Apply**；验证失败保留原场景与草稿。面板切换不会隐式提交。

编辑器明确注册三种内置类型：

| 类型 ID | 默认 owner / 阶段 | 用途 |
| --- | --- | --- |
| `myth.day-night-cycle` | Scene / BeforeAnimation | 昼夜时钟、程序化天空、可选太阳和月亮方向光 |
| `myth.rotator` | Node / BeforeAnimation | 按局部轴与角度/秒旋转节点 |
| `myth.follow-camera` | Node / AfterAnimation | 相机跟随指定目标，设置世界偏移和朝向目标 |

Follow Camera 的 owner 必须具有 Camera 组件，target 必须是另一个节点，不能是该相机的后代。它尊重父节点变换。对已播放动画的对象进行跟随时，保持 AfterAnimation；在动画制作区只拖动时间轴不会执行此行为，应通过场景模拟检查最终镜头。

复制节点子树会复制其节点行为并生成新实例 id，重映射副本内部引用，保留副本外引用。删除节点移除其所属行为；仍被外部行为引用的节点需要先处理引用。场景级行为不会因为引用了一个节点就变成节点组件。

## 场景里的实例数据

示例为模板生成的项目类型；实际节点 ID 以当前文档为准：

```json
{
  "id": "spinner-instance-01",
  "type_id": "project.spinner",
  "version": 1,
  "owner": { "node": "box-node-id" },
  "enabled": true,
  "phase": "before_animation",
  "params": { "speed": 1.0 },
  "state": null,
  "node_refs": {},
  "asset_refs": {}
}
```

| 字段 | 含义 |
| --- | --- |
| `id` | 场景内唯一的实例身份；改名、改参数或重排不变，复制实例生成新值 |
| `type_id` / `version` | 稳定注册类型与精确 codec 数据版本；不是 Rust TypeId |
| `owner` | `"scene"` 或 `{ "node": "NodeId" }` |
| `enabled` / `phase` | 是否执行，以及 `before_animation` / `after_animation` |
| `params` | 作者配置，由类型描述和 codec 校验 |
| `state` | codec 明确支持的可序列化初始/恢复状态；无状态使用 null |
| `node_refs` | 命名的 NodeId 引用，如 `{ "target": "actor-node" }` |
| `asset_refs` | 命名的 AssetId 与资源类型，如 `{ "surface": { "asset": "material-id", "kind": "material" } }` |

引用当前支持 geometry / material / texture / gaussian 类型；NodeId 和 AssetId 属于这一份场景。不要把运行时 NodeHandle、注册表槽位或可执行文件路径放在普通字符串参数里，期待 IO 自动重建引用。跨场景 SceneId 引用与场景调度尚未实现。

Runtime snapshot 可通过 codec 捕获活实例的当前参数/状态；Editor 普通保存使用作者文档重建的实例，不读取 Play 子进程的对象。`state` 不是 SaveGame 系统，不保存 Rust 堆、闭包、指针或协程栈。

### v6 迁移与缺失实现

Scene IO 当前格式为 v6。读取 v2–v5 时，旧行为按数组位置获得确定性的 `legacy/behavior/{index}`，默认 owner 为 Scene、enabled 为 true、阶段为 BeforeAnimation；同内容多个实例仍有独立 ID。保存为 v6 后这些 ID 显式写入文件，后续重排不改变身份。v1 原本没有行为数据。

原生动画侧文件的 URI、内容摘要和数据在升级时保留。格式版本和 codec 版本是两件事：codec 版本变化需应用显式提供迁移，`BehaviorRegistry::migrate_document` 默认拒绝未实现的迁移。

编辑加载 `SceneDocument::instantiate_for_editing` 可以保留未知类型或未知版本，诊断位于 `LoadedScene::behavior_diagnostics`。缺失实现不会构造运行实例；其原始数据仍按 id 保存，禁用实例也不会被遗漏。仅安装一份新目录或稍后注册一个 codec，不会把尚未实例化的数据从快照里删除。

`instantiate_with_registries` 和项目宿主保持严格：缺少实际注册实现时拒绝启动。自定义材质 codec 的加载规则没有随这一行为机制改为宽松。

## Rust 扩展接口

项目模板提供完整可编译的 `ProjectSpinner` 与 `SpinnerCodec`。添加新类型时主要实现：

1. `SceneLogic`：运行逻辑。保留旧 `update(&mut Scene, &Input, dt)`，或使用返回 `BehaviorResult` 的 `update_context(&mut BehaviorContext)`。
2. `BehaviorCodec`：关联具体 `Logic`，validate 检查业务语义，restore 从参数和声明引用构造实例，capture 从当前实例生成 `BehaviorPayload`。
3. `BehaviorTypeDescriptor`：稳定类型身份、显示名、owner 策略、默认阶段/参数/状态、参数表单和引用描述。
4. 在 `registries()` 注册 codec，最后由 main 调用 `myth_preview::run(registries)`。

可用 `BehaviorCodec::descriptor()` 为常规 register 提供描述，或使用 `register_with_descriptor` 显式注册。旧 register 仍支持无描述 codec，其目录保留通用 JSON 编辑入口；一份目录本身不能注册或执行代码。默认 SceneRegistries 为空，可按需调用 `register_standard_behaviors`，也可只注册 DayNightCycleCodec。

`BehaviorLoadContext::owner_node()` 恢复挂载节点；`node("target")` 和对应 asset 方法解析声明引用。capture 使用 `BehaviorCaptureContext` 把实际句柄映射回逻辑 ID。对参数和状态使用 `BehaviorPayload::from_params` / `with_state`，它们拒绝非有限浮点，避免普通 JSON 转换把 NaN/Infinity 变成 null。

类型目录为 schema 1，支持 Bool、Float、Int、String、Enum、Vec3、Color3、Color4，以及独立的必填/可选节点和资产引用。`catalog.validate()` 校验描述，`descriptor.validate_document()` 校验实例与描述的一致性，codec 再验证语义，例如“owner 必须是相机”。目录既不替代 codec，也不提供脚本权限。

## 调度与错误契约

每个模拟 tick 按 **BeforeAnimation → 动画求值 → AfterAnimation → 最终派生状态** 执行。同阶段按实例顺序运行；阶段优先于列表排列。动画控制一般选前阶段，跟随动画目标或修正最终姿态一般选后阶段。

`on_start` 在该激活周期首次更新前调用。restore、添加实例、编辑、Seek 和 prepare_render 不触发它。Pause 不重启，禁用/删除已启动实例触发 on_stop，重新启用后下一 tick 重新开始。宿主正常关闭显式执行 teardown。

每个回调前刷新世界矩阵。回调内部在编辑后立即查询世界变换，应使用 `BehaviorContext::world_transform`；`scene_mut()` 仍是原生 API，不是事务或权限沙箱。回调中新加行为下一 tick 开始执行；删除/禁用会抑制本 tick 后续调用，容器变更在 tick 末提交。

返回错误或可展开的 panic 会停用该实例并记录 id、类型、回调阶段和消息，其他实例继续。错误前的修改和排队请求不回滚。原生 abort、死循环或资源耗尽无法靠 callback 错误边界恢复；项目宿主与编辑器分进程，Stop 会先请求退出，超时终止宿主。运行日志在 Run settings 中查看。

## 验收清单与边界

- 为两个对象分别添加同类型实例，改变其中一个参数；保存重开后 id 与参数应独立。
- 禁用一个实例再 Play，确认它不执行且仍可保存；重新启用后运行。
- 为目标制作平移动画、启用动作启动项，给相机添加 Follow Camera，确认 AfterAnimation 读取本帧姿态。
- 加入项目类型但不构建：场景仍能打开和保存，Viewport preview 提示跳过；Build 后 Play project 完整运行。
- 修改场景但不保存后 Play project，确认预览使用最新已 Apply 值；Stop 后未保存标记与作者状态仍在。
- 改坏 Rust 代码后 Build，确认错误出现在日志，作者场景不被替换；修复后重新 Build / Play。
- 正常暂停、单步、继续和停止；修改源码再次构建，无需重启编辑器。

当前未提供运行中热重载、宿主画面嵌入编辑器、项目全局脚本、跨场景切换、脚本语言 VM、SaveGame 或执行时间预算。下一阶段需在这些能力上分别定义状态迁移、资源上下文和失败恢复规则，见[项目与执行设计](editor-project-scripting-design.md)。

## 开发者自动回归

`verify_native_behaviors` 使用同一个长时间存活的编辑会话，实际生成并构建项目、读取类型目录、执行原生行为，再修改生成的 Rust 源码并验证新逻辑生效。它还检查作者文档和 Undo 历史保留，故意制造编译错误、验证错误日志，最后恢复源码并重新构建。此验证使用无窗口模拟。

在仓库根目录先单独构建验证程序，等待 Cargo 完成：

```powershell
$env:CARGO_INCREMENTAL = "0"
cargo build -j 1 -p myth_editor --example verify_native_behaviors
```

随后直接运行生成的可执行文件，传入一个**尚不存在的新目录**。以下目录仅为示例；重复验证时应换用新名称。程序拒绝已有目录，避免覆盖作者代码。

```powershell
& .\target\debug\examples\verify_native_behaviors.exe "D:\myth-engine\target\native-behavior-check-01"
```

验证进程内部需要再次调用 Cargo 构建项目。这里将外层构建和执行分为两步，避免共享目标目录时的构建锁争用，也方便区分验证程序与项目宿主的构建日志。成功时程序输出各项 `PASS` 和生成项目的位置，保留文件供检查。

独立宿主相机的宽高比黑边与 TAA 使用实际离屏 GPU 渲染验证。此测试需要本机 GPU，默认忽略；显式执行命令为：

```powershell
$env:CARGO_INCREMENTAL = "0"
cargo test -j 1 -p myth_preview --lib preview_camera_letterbox_and_taa_gpu -- --ignored --nocapture
```

该测试渲染 16 帧并检查输出；原生行为回归和此 GPU 测试已在本里程碑实际运行通过。
