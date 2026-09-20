# 编辑器架构与实现约束

Myth Editor 是位于 `demo_apps/editor` 的独立桌面应用，与引擎共享 Cargo workspace。它使用引擎的公开接口和 `myth_scene_io`，为场景创建、属性编辑、预览及保存提供最小工作闭环。初期留在仓库内便于同步验证引擎变化；应用内部按编辑会话、界面、视口和运行时适配分层，后续可以整体迁移为独立项目。

## 代码结构

[`src/lib.rs`](../src/lib.rs) 按制作职责公开以下模块，面板与操作规则归入各自领域。

| 模块 | 职责 |
| --- | --- |
| [`app`](../src/app/mod.rs) | 引擎生命周期、命令协调、后台任务、文件操作与预览切换 |
| [`ui`](../src/ui/mod.rs) | 工作区布局、菜单、层级树、通用 Inspector、界面状态与操作请求 |
| [`scene`](../src/scene/mod.rs) | 场景文档会话、选择与撤销历史、加载保存、运行时同步与恢复 |
| [`project`](../src/project/mod.rs) | 工程场景清单、资源诊断、工作区偏好、Rust 构建与独立宿主 |
| [`assets`](../src/assets/mod.rs) | 内容库、来源重新导入、Gaussian 导入与编辑、材质和 SSS 资产 |
| [`authoring`](../src/authoring/mod.rs) | 与模型无关的能力目录、类型化编辑、分页查询和候选文档验证 |
| [`agent`](../src/agent/mod.rs) | OpenAI 兼容服务、工具调用循环、视口图像编码与 Assistant 面板 |
| [`animation`](../src/animation/mod.rs) | 动画配置、制作姿态、录帧、时间轴、关键帧事务与隔离预览 |
| [`behavior`](../src/behavior/mod.rs) | SceneLogic 实例与 schema 表单、Rust 源文件生成、定位、只读查看和外部编辑入口 |
| [`viewport`](../src/viewport/mod.rs) | 导航、拾取、Gizmo、镜头与编辑器相机设置、工具和输入路由 |
| [`demo_support`](../src/demo_support/mod.rs) | 演示场景与模板、已有示例组件的 codec 和渲染兼容、代码工厂 |

`app` 与 `ui` 的内部文件按协调流程和面板职责拆分；外部使用 `myth_editor::app::EditorApp`、`myth_editor::ui::UiState` 等模块入口。原先平铺的 Rust 路径已迁入职责域，例如 `myth_editor::session` 改为 `myth_editor::scene::session`；旧根路径不保留 `pub use` 别名。

编辑器依赖引擎、Scene IO、[`myth_project`](../../../crates/myth_project/Cargo.toml) 和 [`myth_preview`](../crates/preview/README.md)；引擎 crate 不反向依赖编辑器。`myth_project` 保留为独立项目格式库；预览 SDK `myth_preview` 位于 `demo_apps/editor/crates/preview`，由编辑器工具链维护，crate 名和协议不变。Grid/Volume 代码示例存放在本应用的 [`crates/gpu_lights`](../crates/gpu_lights/README.md)，包名为 `myth_editor_gpu_lights`，设置 `publish = false`，不属于引擎 SDK。目录与 Rust 包名调整不改变场景格式、组件 type ID 或用户项目的 `code/src` 布局。

## 项目代码与演示兼容

新生成的普通项目宿主只注册标准行为和项目自己的示例行为，不依赖 GPU 灯场或 Showcase。演示项目模板显式注册 Showcase codec 和渲染适配器。`myth_preview` 不自动注册 GPU 实现；需要它的项目应在源码中显式接入。已有用户项目的代码不会被重写，更新依赖后的适配由项目代码管理。

若旧宿主依赖历史版本自动注入 Grid/Volume GPU 实现，升级后应在项目代码中补充注册和适配器。可参考[纯代码 GPU 预览宿主](../examples/gpu_field_host.rs)：它显式注册编辑器私有的 [`myth_editor_gpu_lights`](../crates/gpu_lights/README.md)，并通过 `PreviewRenderExtension` 接入渲染。该示例支持 `--describe` 导出目录，以及 `--request <preview-request.json>` 启动已保存的代码组件场景；它不是一个新的编辑器制作模式。

SceneLogic 默认新建目录只包含标准通用类型。项目 **Build / refresh behaviors** 导出的类型目录仍可补充项目组件并创建实例；兼容层能识别已有演示组件，不代表这些类型自动加入普通项目的新建目录。修改项目 Rust 后重新 Build 并启动播放会话，无需重启编辑器。
