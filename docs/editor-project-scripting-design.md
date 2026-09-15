# 项目、多场景与行为执行设计

状态：工程与多场景编辑基础、原生行为组件、可选择执行阶段、项目 Rust 独立宿主已接入。当前可编程入口是项目自己的 Rust 源文件；尚未引入脚本 VM、运行中热重载或跨场景运行调度。项目布局与文件操作见[项目目录指南](editor-projects.md)，行为操作与 API 见[行为组件与项目 Rust 运行指南](behavior-components.md)。

## 当前分层

| 层 | 已实现职责 | 当前边界 |
| --- | --- | --- |
| `myth_project` | 独立项目格式库：目录清单发现、持久 ProjectId / SceneId、场景清单、启动项、共享渲染及可选 Rust 构建配置 | 不依赖编辑器 UI，不持有运行时 Scene 或 GPU 资源 |
| `myth_scene` | `SceneLogic`、行为实例身份与所有者、启用状态、前后阶段、生命周期和错误诊断 | 原生 Rust API；没有脚本执行预算或事务回滚 |
| `myth_scene_io` | 场景 v6、强类型行为 codec、可序列化类型目录和参数描述、未知行为保留 | 文档与目录不包含可执行 Rust 代码 |
| `myth_preview` | 编辑器工具链的预览 SDK，供项目链接独立宿主，严格加载与渲染场景，接收 Pause / Step / Stop | 位于 `demo_apps/editor/crates/preview`，crate 名和协议保持兼容；单场景、独立窗口 |
| Editor | 场景与行为制作、构建配置、Cargo 结果与日志、目录导入、运行快照和进程控制 | 不把项目 Rust 类型动态装入编辑器进程 |

编辑器内部，`project` 负责项目和构建宿主，`behavior` 负责行为参数与源码制作，`scene` 负责作者文档事务与 IO，`app` 协调执行。普通项目模板归 `project/templates`，演示模板归 `demo_support/templates`；已有用户项目的 `code/src` 布局不随应用源码目录调整而改变。其余职责、公开 Rust 路径和私有示例的依赖方向见[编辑器架构](../demo_apps/editor/ARCHITECTURE.md)。

原生 `SceneLogic` 仍是引擎扩展入口。现有 `update(&mut Scene, &Input, dt)` 实现继续工作；新实现可使用 `update_context(&mut BehaviorContext) -> BehaviorResult` 和 `on_start` / `on_stop`。每个实例选择 `BeforeAnimation` 或 `AfterAnimation`，不要求再实现一个 `late_update`。

## 项目、场景与工作区

**项目**以根目录作为创建、打开与保存入口，固定 `project.myth-project.json` 描述内容目录与构建入口，由编辑器管理文件名。清单版本独立于 Scene IO，当前为 schema 1；可选 `rust` 字段及旧项目格式保持不变。

**场景**保存节点、资产、镜头、灯光、环境、动画、行为参数与显式初始状态。Portrait 的三种光照是同一工程中的三个普通场景，共享源 GLB/HDR/LUT，各自保存作者设置；它们没有自动继承或同步修改关系。

**工作区**使用 `.myth-editor/`，保存导航相机和辅助显示偏好、最近场景、恢复信息及临时预览。编辑器相机姿态和运行快照不属于作者场景。

```text
MyProject/
  project.myth-project.json
  README.md
  .gitignore
  scenes/
    main.mythscene
    main.mythscene.assets/     # 原生内容，随场景保留
    studio.mythscene
  assets/                     # 共享源资源，外部导入不会自动搬入
  code/                       # 普通项目首次创建 Rust 行为/模板时生成
    Cargo.toml
    Cargo.lock
    src/main.rs
    src/behaviors.rs
    src/generated_behaviors.rs
    src/behaviors/<module>.rs
  .myth-editor/                # 本地状态，按需生成
    project.json
    recovery/
    build/
    preview/<unique-session>/
```

New project 在目录选择器中接受新建或空目录；Open project folder 选择已有根目录；Save project 更新当前根内的清单。新建流程在相邻临时目录完成初始场景、sidecar 和模板后再发布，失败保留当前会话，选定目标可以重试。打开旧目录优先使用标准清单，否则自动发现唯一旧 `*.myth-project.json`；多个旧清单须用拖放或命令行明确文件。旧文件不会自动重命名，显式选择仍可精准恢复。

新模板自带 README 和 `.gitignore`，默认忽略 `.myth-editor/` 及 `code/target/`。Scene sidecar、源资产、Rust 源码和应用的 Cargo.lock 属于应保留的项目内容。`scenes/`、`assets/` 是标准默认位置；场景仍可登记在项目根内其他合法路径，旧布局不因此失效。

清单中的可选构建配置：

```json
"rust": {
  "manifest": "code/Cargo.toml",
  "package": "myth_project_host",
  "bin": "myth_project_host"
}
```

`manifest` 相对工程目录，必须指向工程内的 Cargo.toml；package / bin 是 Cargo 名称，不是 shell 命令。创建模板时在该 Cargo.toml 中写入所选 Myth SDK 的本地 path 依赖。复制工程到其他机器后需修正这个依赖位置；旧 `crates/myth_preview` 依赖应改为 SDK 下的 `demo_apps/editor/crates/preview`，无需修改 `myth_preview` crate 名或源码调用。编辑器不会自动改写已有项目依赖；清单的相对路径并不自动使 SDK 依赖可移植。

打开工程只读取内容和配置。用户明确点击 Build / Play 后才运行 Cargo 和项目宿主。初始化模板遇到已有 `code/` 会拒绝覆盖；已有代码可通过 Run settings 绑定其 manifest / package / bin。

### 身份与保存边界

- ProjectId / SceneId 持久保存；改名和场景另存位置保留 SceneId，复制为新场景生成新 SceneId。
- NodeId、AssetId、行为实例 id 作用域都是单份场景。它们不能代替另一个场景的运行时 NodeHandle。
- 清单中的场景路径相对清单目录；资源 URI 继续相对各场景文件目录。加入工程不会改变资源解析基准。
- 场景清单检查重复 ID、重复文件、路径逃逸与启动项有效性。移除清单项不删除源文件。
- 先保存目标场景与原生侧文件，再原子更新清单；源 GLB、HDR、纹理和 LUT 不因普通保存被重写。
- 工程与场景分别记录未保存状态。Save project 保存清单；保存当前工程内场景时也会提交待保存的清单修改。
- 一次编辑一个场景。打开工程优先恢复有效最近场景，否则选择启动项；当前 Play project 使用正在编辑的场景快照，尚不根据启动项运行完整工程流程。

每个 `LoadedScene` 持有配套 Scene、AssetServer 和 SceneBindings。独立宿主使用该资产上下文渲染；不能仅把 Scene 移交给 SceneManager 后继续使用另一份 engine.assets。

## 行为组件与持久化

场景 v6 为每个 `BehaviorDocument` 增加稳定 `id`、`owner`、`enabled` 和 `phase`。owner 可以是整个场景，或一个稳定 NodeId；它与可选的目标引用是不同概念。一个节点可以挂载多个同类型实例，每个实例拥有独立身份和运行状态。

原有 type_id / version / params / state / node_refs / asset_refs 保持原用途。可编程类型的源文件放在项目代码中，场景只保存数据与注册类型身份。将 DLL 路径、Rust 类型名或 NodeHandle 写进 JSON 不能使其成为可加载行为。

- `BehaviorRegistry` 将稳定类型 ID 与一个强类型 `BehaviorCodec::Logic` 关联，承担 validate / restore / capture。
- `BehaviorTypeDescriptor` 提供显示名、所有者策略、默认参数/状态、默认阶段、字段类型和类型化引用；`BehaviorCatalog` 可导出为 JSON。
- 字段支持 bool、浮点、整数、字符串、枚举、Vec3、RGB / RGBA 颜色；节点和资产引用有独立字段与必填标记。
- 目录校验只检查元数据及参数描述。Rust codec 继续校验业务语义；元数据匹配不意味着编辑器拥有该行为的实现。
- 同一 Rust Logic 类型只注册一个类型 ID。自定义新类型使用新 Rust 类型；一个类型可产生任意多个场景实例。

旧 v2–v5 行为没有实例 ID，按原数组位置迁移为确定性的场景局部 `legacy/behavior/{index}`，缺省 Scene / enabled / BeforeAnimation。相同内容的多个实例不会合并。保存为 v6 后显式固定 ID；重排不再改变身份。v4/v5 原生动画侧文件的 URI 与摘要在迁移时保留。旧 v1 无行为数据，沿现有规则升级。

严格加载要求精确注册类型及 codec 版本。版本变化由应用显式调用 `BehaviorRegistry::migrate_document`；没有迁移实现时拒绝，不自动猜测参数含义。编辑器使用 `instantiate_for_editing` 保留缺失或版本不匹配的实现，提供诊断、允许保存；它们没有运行实例，不参与执行。capture 按 ID 合并已运行实例与保留的原始数据，禁用实例也不会丢失。

## 执行阶段与生命周期

```text
输入与本帧时间
  → 更新模拟帧的变换边界
  → BeforeAnimation：按实例顺序 on_start（首次）→ update
  → AnimationMixer 求值
  → AfterAnimation：按实例顺序 on_start（首次）→ update
  → 提交行为增删、启用与关闭请求
  → 刷新最终世界矩阵、骨骼、Morph 和渲染派生状态
```

同阶段保持作者文档顺序。每个回调前刷新世界矩阵，使后续行为能观察前一个行为与动画的修改。回调内部“修改后立即读取世界变换”应使用 `BehaviorContext::world_transform`；直接读取 scene 缓存不隐含一次刷新。

动画播放、停止、速度和权重控制通常选择 BeforeAnimation；镜头跟随、最终姿态修正选择 AfterAnimation。不同阶段的先后优先于列表位置。多个行为写同一属性时后写覆盖，当前没有自动冲突求解。

restore、添加实例和 `prepare_render` 均不触发生命周期。第一次模拟更新前调用 on_start；暂停不重启实例，单步推进固定时间；禁用或移除已启动实例调用 on_stop，重新启用后在下一次更新重新 on_start。节点所有者删除时移除其行为；场景行为不会因某个被引用节点删除而自动变成节点组件。

在回调里请求新增的行为从下一 tick 开始运行；移除或禁用请求会抑制其本 tick 尚未执行的回调，实际容器变更在 tick 末完成。递归 Scene::update 不会重入本次调度。宿主正常 Stop 明确关闭生命周期；一般对象 Drop 不隐含任意用户回调。

### 原生错误隔离的实际契约

返回错误或可展开的 panic 会产生带实例、类型、生命周期阶段的诊断，停用该实例并尝试停止，其他实例继续。**原生回调不是事务**：错误前的场景修改、实例内部状态和已经排队的请求不会回滚。

项目代码在独立进程运行，使宿主退出与编辑器作者文档隔离；这不是 Rust 沙箱。原生代码可以调用系统 API，也可能阻塞、耗尽资源或终止自身进程；当前没有指令预算。Stop 先请求宿主退出，超时后终止该进程。因此恢复后的运行变量、全局副作用或 SaveGame 均不属于本里程碑的保证。

## 编辑器与独立宿主流程

1. 打开项目目录，由 New Rust behavior 或 Run settings 初始化 Rust 模板，或应用已有 Cargo 配置；Save project 将配置保存到当前项目。
2. Build / refresh behaviors 编译项目，再启动其 `--describe` 入口取得并校验目录。协议入口不加载场景或调用行为生命周期；导出过程仍是在独立进程运行项目的 Rust main / 注册代码。
3. SceneLogic 使用目录生成属性表单，作者选择 owner、参数、引用、启用状态及阶段，再显式 Apply。
4. Play project 为当前已应用但可未保存的作者场景创建临时快照，保留原资源解析基准，构建并启动独立窗口；所有行为均由项目宿主的实际注册表严格预检。
5. Pause / Resume / Step / Stop 控制该宿主。Stop 后作者场景、撤销历史和未保存状态保留，运行中修改不自动写回。

Viewport preview 是编辑器内部的快速动画和内置行为预览。缺失项目实现时显示明确提示并跳过这些行为；完整项目行为应使用 Play project。动画姿态制作/Seek 只采样动画，不执行行为。

修改 `code/src/behaviors.rs` 后，停止旧宿主并重新 Build / Play 即可；编辑器无需重启。当前不在运行中替换代码，不迁移活动 Rust 对象，也不把独立窗口图像嵌入编辑器视口。

## 后续阶段

1. **项目运行与场景切换**：增加驻留项目状态、启动项运行语义、SceneId 引用和调度 API；候选 Scene / AssetServer / bindings 完整准备后，在帧边界整体切换。失败保留旧活动场景；过期异步结果不能覆盖新请求。
2. **代码工具与重载**：源码导航、构建诊断跳转、构建缓存；随后再设计停止重建或候选替换与状态迁移。现有行为 state 不是整个 Rust 堆的存档。
3. **可选脚本后端**：在同一 owner / phase / refs / catalog 边界上增加 VM 适配器，再选择语言并验证操作预算与宿主权限。此前 Rhai-first 只是候选方案，本次没有选定或实现 Rhai / Lua。
4. **共享资产与打包**：独立场景之间共享不可变资源缓存、可移植依赖包、Prefab / Variant / 叠加场景。共享源文件不等于共享可变材质与行为状态。

运行时场景切换尚未开放 `request_scene` 等 API；也没有 on_event、协程恢复、SaveGame、脚本反向时间播放或网络同步。相关能力必须在实现时补齐版本、生命周期和失败恢复契约。
