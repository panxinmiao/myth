# Myth Editor 架构

编辑器是 `demo_apps/editor` 中的应用层。引擎负责场景、资源、动画、渲染和持久化；编辑器负责制作状态、操作事务、工作区和预览会话。当前按职责整理目录，便于继续扩展，也为以后单独迁移编辑器项目保留依赖边界。操作说明见 [README](README.md)，阶段规划见 [ROADMAP](ROADMAP.md)。

## 十一个顶层职责

[`src/lib.rs`](src/lib.rs) 公开以下模块。领域内部既可以有数据操作，也可以有对应面板；`ui` 负责组合工作区，不集中承载所有领域逻辑。

| 模块 | 主要职责与内部落点 |
| --- | --- |
| [`authoring`](src/authoring/mod.rs) | 可序列化的创作操作、能力 Schema、稳定 ID 查询和纯数据候选准备；复用各领域的校验与编辑函数 |
| [`agent`](src/agent/mod.rs) | 模型连接、可取消的工具循环、对话面板和视口图像编码；不直接拥有或写入场景文档 |
| [`app`](src/app/mod.rs) | `EditorApp` 状态与应用生命周期；执行 UI 请求、协调后台任务、安装场景候选结果、管理各类预览 |
| [`ui`](src/ui/mod.rs) | 菜单、层级树、通用属性检查器、工作区布局；持有面板状态，输出 `UiAction` |
| [`scene`](src/scene/mod.rs) | `session` 持有作者文档、选择和 Undo；`workflow` 执行 IO 与构造运行时；`runtime_sync` 同步属性；`recovery` 管理恢复快照 |
| [`project`](src/project/mod.rs) | `catalog` / `workspace` 管理项目与多场景；`assets` 诊断项目资源；`runtime` 管理 Rust 构建与宿主；`config` / `renderer_preferences` / `source_watch` 管理偏好和来源变化 |
| [`assets`](src/assets/mod.rs) | `browser` 管理场景内容和放置；`library` 管理项目素材索引、依赖副本、检索面板和实例化；`reimport` 合并来源更新；`gaussian` 负责导入与检查；`materials` 负责材质库、编辑与 SSS profile |
| [`animation`](src/animation/mod.rs) | `authoring` / `curves` 与 `keyframes` 处理制作数据；`editor` / `workbench` 提供面板；`pose` / `preview` 隔离采样状态；`selection` / `runtime_sync` 协调选择和安装 |
| [`behavior`](src/behavior/mod.rs) | `editor` 管理行为实例和草稿；`inspector` 根据 schema 生成表单；`sources` 生成、登记与定位 Rust 类型；`code_editor` 提供源码只读查看和外部编辑入口 |
| [`viewport`](src/viewport/mod.rs) | `controller` 实现编辑导航、拾取和 Gizmo；`camera` 编辑场景镜头；`settings` 管理编辑相机偏好；`controls` 绘制视口工具；`input` 路由播放输入；`interaction` 定义共享变换模式 |
| [`demo_support`](src/demo_support/mod.rs) | `scenes` 组装参考工程；`templates` 提供演示宿主；`showcase_authoring` / `gpu_fields` 保留代码工厂；显式注册示例 codec 并适配渲染 |

## 应用协调层

`app` 的文件共同实现一个 `EditorApp`。内部协调模块保持私有，对外入口仍是 `myth_editor::app::EditorApp`，另提供 smoke 验证入口；拆分的目的在于让事件处理、文档操作和异步完成各有明确位置。

| 文件 | 职责 |
| --- | --- |
| [`app/mod.rs`](src/app/mod.rs) | 应用状态、操作意图、后台结果和待处理会话类型；公开应用类型与 smoke 入口 |
| [`app/lifecycle.rs`](src/app/lifecycle.rs) | `AppHandler` 初始化、窗口事件、逐帧更新、渲染与退出；收集输入和快捷键 |
| [`app/agent.rs`](src/app/agent.rs) | 主线程工具调度、项目/场景/版本保护、异步候选加载与一次 Undo 提交、带来源信息的视口观察 |
| [`app/asset_library.rs`](src/app/asset_library.rs) | 当前项目目录加载、文件选择、后台复制与验证、素材库发布、可撤销的场景使用；`app/agent/library.rs` 将同一套解析和实例化接入 Agent 候选 |
| [`app/editing.rs`](src/app/editing.rs) | UI 编辑请求、Inspector 事务、场景候选安装、动画与姿态制作、场景和材质预览 |
| [`app/files.rs`](src/app/files.rs) | 新建、打开、导入、保存、内容放置，以及未保存或未应用修改的处理 |
| [`app/project.rs`](src/app/project.rs) | 项目命令、多场景清单操作、构建与独立宿主控制、行为源码命令 |
| [`app/background.rs`](src/app/background.rs) | 后台任务启动和完成处理、资源扫描、来源检测、偏好落盘与恢复快照 |
| [`app/tests.rs`](src/app/tests.rs) | 应用协调规则回归 |
| [`app/smoke.rs`](src/app/smoke.rs) | 使用实际渲染与 UI 的 smoke 验证入口 |

新的业务规则先落在对应领域模块，`app` 只负责调度和安装结果。例如 Gaussian 来源识别在 `assets::gaussian::import`，而选择文件与完成导入后的场景替换由 `app` 协调。

## UI 组合层

公开入口保留在 `myth_editor::ui`，包括 `draw`、`UiState`、`UiInput`、`UiOutput` 和 `UiAction`。`state` 等私有文件的拆分不要求调用方依赖它们。

| 文件 | 职责 |
| --- | --- |
| [`ui/mod.rs`](src/ui/mod.rs) | 组合工作区、停靠面板和视口，协调面板选择，汇总操作请求 |
| [`ui/state.rs`](src/ui/state.rs) | UI 状态与输入输出类型、面板草稿、类型目录和选择协调 |
| [`ui/menus.rs`](src/ui/menus.rs) | 全局菜单、通用对象 Add 菜单与场景播放控件 |
| [`ui/hierarchy.rs`](src/ui/hierarchy.rs) | 场景层级树、对象行、选择与可见性请求 |
| [`ui/inspector.rs`](src/ui/inspector.rs) | 通用对象、制作姿态、场景和材质 Inspector 的组合 |
| [`ui/widgets.rs`](src/ui/widgets.rs) | 通用样式、数值、向量、颜色与资产描述控件 |
| [`ui/display_name.rs`](src/ui/display_name.rs) | 长名称显示省略、完整提示与稳定选择身份 |
| [`ui/render_settings.rs`](src/ui/render_settings.rs) | 环境、灯光阴影、相机 AA、场景后处理等文档表单 |
| [`ui/review.rs`](src/ui/review.rs) | 重新导入与资源清理的审查对话框 |
| [`ui/tests.rs`](src/ui/tests.rs) | 使用真实 egui 面板的选择、草稿保护和布局回归 |

动画时间轴留在 `animation::keyframes::timeline`，材质表单留在 `assets::materials::editor`，行为 schema 表单留在 `behavior::inspector`。跨领域共用的视口变换模式归 `viewport::interaction`，避免视口控制器依赖 UI 实现。

## 文档、界面与运行时边界

场景、相机、持久渲染视图、输出目标与窗口的边界见[正交组合模型](../../docs/render-view-architecture.md)，应用接入见[多视图与素材预览设计](../../docs/editor-views-and-previews.md)。现有 Camera monitor 共享主 GPU 设备，但相机和形变历史仍需迁移为逐视图状态；owner/observer 只作为当前管线的内部过渡约束。标准 AppRunner 与 myth_egui 目前仍是单原生窗口接线。

作者数据以 `SceneDocument` 为准，运行时 `Scene` 及其资源是文档加载或预览得到的状态。保持这一区分，才能让保存、Undo 和停止播放具有一致含义。

| 状态 | 所有者与规则 |
| --- | --- |
| 场景作者文档 | `scene::session::EditorSession` 保存当前文档、选择、修改状态与历史；领域操作校验候选文档后提交事务 |
| 未应用表单与制作草稿 | UI 和各领域面板持有；显式 Apply 才提交，切换对象、场景或进入后台操作时保护草稿。连续属性拖动可先预览文档修改，结束时合并为一次 Undo |
| 项目与本地偏好 | `myth_project` 定义项目场景清单和目录发现规则；`project::layout` 创建标准布局，`project::workspace` 协调内容发布，`project::config` 管理 `.myth-editor` 偏好。编辑相机姿态和辅助线开关不写成场景对象 |
| 编辑场景运行时 | `LoadedScene` 由 IO 创建。可安全同步的属性通过 `scene::runtime_sync` 或 `animation::runtime_sync` 安装；需要重建的操作在候选加载成功后替换 |
| 临时制作与预览 | 动画姿态、材质预览和 Viewport preview 使用独立状态；播放时间、阻尼及行为运行结果不会因停止预览而自动写回作者文档 |
| 项目原生运行 | `project::runtime` 构建项目代码并启动 `myth_preview` 宿主；项目 Rust 行为不动态加载进编辑器进程 |

面板绘制返回类型化操作请求，不在 egui 绘制闭包中直接读写场景文件或安装运行时。应用完成 UI 后执行请求，后台任务返回候选结果或错误。加载失败应保留当前可用会话。新操作应沿用这条事务路径，避免只改运行时而丢失保存信息，或先删除当前场景再尝试加载。

项目素材库与场景作者文档独立：`assets::library::storage` 保存 `assets/library/index.json` 及带摘要的文件副本，`usage` 用既有模型、Gaussian 和 Scene IO 工作流加载资源并分配新的场景 ID。库条目不是运行时实例或 prefab 继承关系。UI 和 Agent 共用 `resolve_entry` 与 `usage::instantiate`；库导入先暂存、引擎验证后发布，场景使用先构造完整候选再提交。场景引用普通资源路径，运行时和独立预览宿主不依赖素材库索引。格式、迁移和首版边界见[项目素材库指南](../../docs/editor-asset-library.md)。

播放输入由 `viewport::input` 根据视口、实际镜头画面范围和 UI 交互状态路由。场景 Orbit 等运行时控制器属于标准行为；编辑导航由 `viewport::controller` 处理。新增控制器应复用引擎输入和行为接口，面板只提供参数与绑定入口。

## 演示代码与依赖方向

引擎 crate 不依赖 `myth_editor`、预览 SDK 或编辑器私有示例。依赖从应用指向引擎：编辑器使用 `myth_scene_io`、独立的 `myth_project` 项目格式库，以及由编辑器工具链维护的 `myth_preview`；演示适配器选择性地使用 Showcase 和私有代码组件。普通用户项目模板不依赖这些演示模块。

[`myth_preview`](crates/preview/README.md) 位于 `demo_apps/editor/crates/preview`，设置 `publish = false`，供编辑器和项目原生宿主共同依赖，无需引入整个 `myth_editor`。它向用户项目开放 `run`、注册表类型、渲染扩展与版本化进程协议，因此必须维护公共契约，不能按任意私有实现变更。此次只迁移目录，保留 crate 名、源实现、API 和协议版本。旧宿主需将 Cargo 清单中的 SDK 依赖路径更新为 `<sdk-root>/demo_apps/editor/crates/preview`；编辑器不重写用户源码。`myth_project` 继续留在 `crates/myth_project`，保存可由多个工具复用的项目格式边界。

Grid/Volume 代码示例位于 [`demo_apps/editor/crates/gpu_lights`](crates/gpu_lights/README.md)，Rust 包名为 `myth_editor_gpu_lights`，其 [Cargo 清单](crates/gpu_lights/Cargo.toml) 设置 `publish = false`。它从旧引擎目录迁入应用目录，用来演示固定 GPU 灯场的持久化与显式渲染接线，不是引擎 SDK 或通用 GPU 创作模型。私有 crate 可以依赖引擎；引擎和 `myth_preview` 不反向依赖该 crate。

`demo_support::register_compatibility` 与 `demo_support::PreviewAdapter` 支持打开已有演示场景。App 通过公共 `PreviewRenderExtension` 接口调用适配器；Grid/Volume 与 Lumen 的交接规则留在演示层。默认 Behavior 创建目录只包含标准类型。已有组件可补充 Inspector 描述以保留参数编辑，但不因此进入普通 Add 列表；项目显式提供的类型目录可以用于创建。

自定义 GPU 内容由项目代码注册 codec，并通过 `myth_preview::run_with_extension` 接入渲染。可参考 [`examples/gpu_field_host.rs`](examples/gpu_field_host.rs)。仅保存参数不会把渲染代码装入宿主；既有宿主需要显式选择所需实现。

## 模板归属

编辑器源码模板按用途存放。新项目以目录为入口，固定使用 `project.myth-project.json`，创建 `scenes/`、`assets/`、`README.md` 和 `.gitignore`。`code/` 与 `.myth-editor/` 按需生成。完整约定见[项目目录指南](../../docs/editor-projects.md)。旧项目的清单名、目录和源码不自动迁移。

| 模板 | 用途与生成位置 |
| --- | --- |
| [`project/templates/project_readme.md`](src/project/templates/project_readme.md) | 新项目根目录的 `README.md`，说明内容布局、代码入口和移动项目的条件 |
| [`project/templates/project_behaviors.rs`](src/project/templates/project_behaviors.rs) | 普通项目的 `code/src/behaviors.rs`；标准注册表与项目 Rust 示例，使用 `myth_preview`，不要求 Showcase |
| [`demo_support/templates/showcase_behaviors.rs`](src/demo_support/templates/showcase_behaviors.rs) | 演示工程的 `code/src/behaviors.rs`；显式注册 Showcase 并提供 Lumen 渲染适配器 |
| [`behavior/templates/scene_behavior.rs`](src/behavior/templates/scene_behavior.rs) | 新建场景级 Rust Behavior 的源文件骨架 |
| [`behavior/templates/node_behavior.rs`](src/behavior/templates/node_behavior.rs) | 新建节点级 Rust Behavior 的源文件骨架 |

`project::runtime` 负责初始化项目构建入口；`behavior::sources` 负责后续类型的源码与登记文件。用户工程仍使用 `code/Cargo.toml`、`code/src/main.rs`、`code/src/behaviors.rs`、`code/src/behaviors/<module>.rs` 和生成的注册模块。应用目录整理不会移动或重写已有用户源码，也不会自动给普通项目加入私有 GPU crate。

## Rust 路径迁移与格式兼容

旧平铺模块迁入职责域，crate 根不保留旧模块的 `pub use` 别名。使用编辑器库的测试、工具或外部调用方需要更新 `myth_editor::…` 路径；这是编辑器 Rust 源码接口的变化，不是 Scene IO 格式迁移。以下路径均相对于 `myth_editor::`，`app`、`ui` 的公共入口按前述说明保留。

| 原模块 | 当前模块 |
| --- | --- |
| `animation_authoring` | `animation::authoring` |
| `animation_curves` | `animation::curves` |
| `animation_editor` | `animation::editor` |
| `animation_pose` | `animation::pose` |
| `animation_preview` | `animation::preview` |
| `animation_runtime_sync` | `animation::runtime_sync` |
| `animation_selection` | `animation::selection` |
| `animation_workbench` | `animation::workbench` |
| `keyframe_editor` | `animation::keyframes::editor` |
| `keyframe_operations` | `animation::keyframes::operations` |
| `keyframe_timeline` | `animation::keyframes::timeline` |
| `app` | `app`（目录入口） |
| `smoke` | `app::smoke` |
| `content_library` | `assets::browser` |
| `material_assets` | `assets::materials::library` |
| `material_editor` | `assets::materials::editor` |
| `sss_profiles` | `assets::materials::sss_profiles` |
| `gaussian_editor` | `assets::gaussian::editor` |
| `gaussian_import` | `assets::gaussian::import` |
| `reimport` | `assets::reimport` |
| `behavior_code_editor` | `behavior::code_editor` |
| `behavior_inspector` | `behavior::inspector` |
| `behavior_sources` | `behavior::sources` |
| `logic_editor` | `behavior::editor` |
| `project_assets` | `project::assets` |
| `project_catalog` | `project::catalog` |
| `project_config` | `project::config` |
| `project_panel` | `project::panel` |
| `project_runtime` | `project::runtime` |
| `project_workspace` | `project::workspace` |
| `renderer_preferences` | `project::renderer_preferences` |
| `source_watch` | `project::source_watch` |
| `recovery` | `scene::recovery` |
| `runtime_sync` | `scene::runtime_sync` |
| `session` | `scene::session` |
| `workflow` | `scene::workflow` |
| `ui` | `ui`（目录入口） |
| `display_name` | `ui::display_name` |
| `review_panel` | `ui::review` |
| `render_settings` | `ui::render_settings` |
| `camera_editor` | `viewport::camera` |
| `editor_camera` | `viewport::settings` |
| `preview_input` | `viewport::input` |
| `viewport_controls` | `viewport::controls` |
| `viewport` | `viewport::controller`（原视口实现） |
| `showcase_scenes` | `demo_support::scenes` |

旧 GPU 包名 `myth_gpu_lights` 改为 `myth_editor_gpu_lights`，源代码路径改为 `demo_apps/editor/crates/gpu_lights`。手工接入该代码示例的宿主需要修改 Cargo 路径依赖和 Rust 导入后重新构建。场景中的 `myth.gpu-light-field`、`myth.gpu-light-field.emitter` type ID、codec 版本和载荷保持不变，因此已有文件继续使用原 ID，通过显式兼容注册加载；不根据新 crate 名重写场景数据。

## 新能力放在哪里

新增创作能力遵循“可发现、可理解、可执行、可检查、可撤销”的约定：参数与引用规则有描述；操作有明确类型和失败结果；先验证候选，再通过文档事务安装；查询能够观察实际结果。面板与工具复用领域函数，模型供应商协议留在编辑器 Agent 层。第一版只对已实现的工具范围提供这些保证，不把现有全部 UI 功能声明为已经工具化。详见[场景助手与创作 API](../../docs/editor-agent.md)。

模型请求和候选准备在后台执行。候选的基础项目、场景路径、资源根和文档 revision 在加载完成与最终 Apply 时复核；未 Apply 面板、拖动、播放和文件任务阻止提交。原始场景在候选审查期间保留，Apply 创建一条 Undo。工具无法自行 Apply、保存、执行 shell 或生成源码。停止模型会使排队中的旧工具失效；源码和磁盘写入不属于场景 Undo。

视口观察使用渲染器 final-LDR 单帧回读，仅编码场景图像范围。请求与帧绑定 revision、proposal ID、相机与帧时间；错误渲染、过期候选与超时不会返回冒充有效场景的图片。图像编码在后台完成，最长边 1280，完整 data URL 至多 4 MiB。模型连接配置属于 `.myth-editor` 本地偏好；API key 可来自不持久化且 Debug 脱敏的会话密码框，或在用户发起模型查询、Send 时从环境读取。会话密钥绑定服务地址，切换服务或项目时清除。

`ServicePreset` 根据已有 URL 识别 OpenRouter、OpenAI、DeepSeek，保留旧配置格式与自定义地址。`ModelDiscovery` 使用独立可取消的后台任务请求同源 `/models`，不发送场景或消息；输入密钥后短暂防抖触发，启动时不自动联网。响应限制 8 MiB、10,000 条记录，模型 ID 去重，工具/图片能力保留 supported / unsupported / unknown 三态。`AgentWorkspace` 通过连接与凭据修订号丢弃过期列表；切换项目同时取消查询并清理缓存。列表和查询状态不持久化，模型选择不会清除同源能力信息。

HTTP 错误只展示有长度限制、经过密钥和凭据样式文本脱敏的结构化 message/code/param，并尝试遮除回显的消息原文，忽略原始正文、headers 与 metadata。HTTP 200 中的顶层 error 同样视为失败。模型服务报告的能力用于 UI 和 Send 入口检查；未知能力与手动 ID 保留兼容服务回退路径，不把缺少元数据当作确认支持。

| 需求 | 首选落点 |
| --- | --- |
| 新持久化字段或运行时行为 | 先在引擎 / `myth_scene_io` 定义数据和加载契约，再在对应编辑器领域接入事务与表单 |
| 新资源格式、重复放置或来源更新 | `assets`；项目范围的路径诊断和扫描在 `project::assets` |
| 动画录制、曲线或批量关键帧操作 | `animation`；提交时复用文档事务与运行时同步 |
| 行为 schema、实例操作或源码入口 | `behavior`；项目编译和宿主生命周期在 `project::runtime` |
| 新相机控制、拾取或视口工具 | `viewport`；运行时可复用控制器放入公共行为层 |
| 全局菜单、面板布局或共用控件 | `ui`；领域专用表单仍由各领域持有 |
| 新文件工作流与异步操作 | 领域模块实现可验证的数据操作，`app` 负责意图、后台执行和结果安装 |
| 固定演示配方或示例 GPU 扩展 | `demo_support`、演示模板或显式代码示例；不加入通用编辑器创建目录 |

验证入口随职责保留：局部规则使用领域单元测试，完整文档事务和实际 egui 交互使用 [`tests`](tests)，原生宿主与 GPU 输出使用 [`examples`](examples)。目录整理后的编译和运行结果以实际执行记录为准，历史里程碑记录不代替本次验证。

## 模块整理验证（2026-09-15）

- 166 项单元测试、61 项集成测试通过，覆盖动画制作、面板草稿、项目与多场景、保存和 Undo、重新导入、旧 GPU 组件及 Showcase 场景。
- Editor、私有 GPU crate 与 Showcase 的所有 targets 通过严格 Clippy；Showcase 原生、WASM 和根目录 `hero_capture` 构建检查通过，已复现的 4 组未使用代码警告消除。
- Release 编辑器实际渲染 16 个 UI 状态，包含导入骨骼动画自动播放、关键帧工作区、来源审查和行为源码面板；所有 smoke 断言通过。
- 24 项实际 GPU 图像比较通过；重新构建的私有 GPU 示例宿主能加载整理前保存的 Grid / Volume 场景，并完成模拟、窗口渲染和暂停 / 单步 / 继续 / 停止。

此次拆分保留了既有测试和行为模板。另行核对应用方法及 UI 代码项，在规范化模块路径、导入和内部可见性后，方法体、控件 ID 与执行顺序保持一致。

## 项目目录与预览 SDK 验证（2026-09-15）

- 258 项测试通过：Editor 单元测试 159 项，项目格式库 39 项，预览 SDK 11 项，以及项目目录、工作区、配置、宿主 UI、扩展边界和演示项目集成测试 49 项。
- 覆盖标准目录及旧清单发现、混合大小写歧义、旧工作区恢复、目录搬迁后资源重载、按需创建代码、失败重试、发布冲突及替换临时目录时的内容保护。
- Editor、`myth_project` 和 `myth_preview` 的全部 targets / features 通过严格 Clippy；Release 编辑器和项目示例构建成功，16 个实际 GPU / UI smoke 状态通过。
- 用新目录生成普通 Rust 行为项目，以独立 Cargo workspace 离线构建 Release 宿主；成功导出 `project.spinner` 目录并模拟 60 帧，节点旋转符合预期，作者场景文件保持不变。

目录新建在独立暂存目录中准备内容，完成后发布并从最终路径重开；显式旧清单创建 API 保持原行为。项目与场景 schema 不变，Rust 预览 SDK 的包名和协议不变，旧本地 SDK path 依赖需要按迁移说明调整。

## 场景助手 AI1 验证（2026-09-15）

- 265 项测试通过：199 项 Editor 单元测试、66 项创作、配置、项目工作区、宿主 UI、动画工作区和视口集成测试。单元测试使用默认并行模式，包含本机 HTTP 工具调用、取消、超时、响应限制及可选图片传输。
- 从空场景创建展示对象、材质、镜头和 5 秒 TRS 动画，实际加载、推进动画、保存重开并一次 Undo；从已有 GLB 来源放置、再编辑时源文件保持原样。验证失败和过期候选不改变作者文档。
- 实际 egui 鼠标交互验证候选审核时可切换行为选择，跨帧保留且禁用删除；连接偏好兼容旧配置，仅保存服务地址、模型和密钥环境变量名称，不改写场景或项目清单。
- Release 编辑器完成 18 个 GPU/UI smoke 状态；视口回读经过实际 GPU 帧、裁切与图片编码，只包含场景图像。界面截图另用于检查 Assistant 配置、候选和中文显示。
- Editor 所有 targets/features 通过严格 Clippy（`--no-deps`）。完整依赖链的 Clippy 仍受到 `myth_gaussian` 既有警告影响，本次未修改该 crate。

模型协议使用本机 HTTP 测试服务验证；未使用用户密钥调用真实云端服务。模型生成效果与各兼容服务的实际支持情况，需要使用配置好的 endpoint/model 另行验收。GPU smoke 的助手候选来自确定性工具请求，不冒充真实模型生成结果。
