# 编辑器测试与验收

命令均在仓库根目录运行。GPU 验证依赖可用图形设备和对应的示例资源。

## 会话、保存与面板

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

## 动画制作

无窗口 Release GPU 验收：

```powershell
$env:CARGO_INCREMENTAL = '0'
cargo run -p myth_editor --release --example animation_authoring_smoke
```

输出 `target/editor-animation-authoring-*.png`，覆盖 0/2/4 秒镜头、返回默认姿态、删除和撤销恢复，并比较实际场景视口像素。

## 灯光、材质与镜头

Release GPU 回归命令：

```powershell
$env:CARGO_INCREMENTAL='0'
cargo run -p myth_editor --release --example workbench_smoke
```

该回归比较无照明、Ambient、HDR IBL、阴影开关/撤销、曝光以及连续 TAA 镜头画面，截图输出到 `target/editor-workbench-*.png`。

## Showcase 画面对照

```powershell
$env:CARGO_INCREMENTAL='0'
cargo run -p myth_editor --release --example showcase_parity
```

此回归对 Portrait / Orrery 六套预设的 0 秒和 1 秒，比较原 showcase、编辑器场景相机、保存重开三者的 GPU 图像，并验证自由相机继承 TAA 与独立 MSAA 的连续帧。输出到 `target/editor-showcase-parity`。其余四个示例现由独立的演示支持层加载；模板画面验证不代表具备相应的纯 UI 制作入口。演示内容见 [演示工程指南](../../../docs/zh/editor/showcase-projects.md)。

其余四个示例使用 `cargo run -p myth_editor --release --example showcase_remaining_parity`，默认输出 `target/editor-showcase-remaining-parity/`。

## 行为组件验收


- 为两个对象分别添加同类型实例，改变其中一个参数；保存重开后 id 与参数应独立。
- 禁用一个实例再 Play，确认它不执行且仍可保存；重新启用后运行。
- 为目标制作平移动画、启用动作启动项，给相机添加 Follow Camera，确认 AfterAnimation 读取本帧姿态。
- 加入项目类型但不构建：场景仍能打开和保存，Viewport preview 提示跳过；Build 后 Play project 完整运行。
- 修改场景但不保存后 Play project，确认预览使用最新已 Apply 值；Stop 后未保存标记与作者状态仍在。
- 改坏 Rust 代码后 Build，确认错误出现在日志，作者场景不被替换；修复后重新 Build / Play。
- 正常暂停、单步、继续和停止；修改源码再次构建，无需重启编辑器。

当前未提供运行中热重载、宿主画面嵌入编辑器、项目全局脚本、跨场景切换、脚本语言 VM、SaveGame 或执行时间预算。
