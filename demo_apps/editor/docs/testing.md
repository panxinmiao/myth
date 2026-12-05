# 编辑器测试与诊断

命令均在仓库根目录运行。GPU 验证依赖可用图形设备和对应的示例资源。

## 会话、保存与面板

```sh
cargo test -p myth_editor
cargo run -p myth_editor -- --smoke-test
```

`cargo test` 覆盖编辑会话与保存流程。无窗口的 GPU 冒烟测试使用实际场景和面板，覆盖素材导入与重新导入、项目资源与依赖、恢复、动画和 GLB 骨骼动画播放。截图写入 `target/editor-*.png`，测试工程与恢复数据写入 `target/editor-smoke-project`。

导入模型后如果出现播放或材质更新绘制异常，可用同一个渲染器切换作者场景与播放场景，并对比截图。使用 Release 构建可以覆盖关闭调试断言后的缓存行为。

```sh
cargo run -p myth_editor --release --example recovery_render_diagnostic -- --import "path/to/model.glb" --output-dir target/recovery-diagnostic --assert-stable
```

将示例路径换成要检查的 GLB。也可用 `--scene` 指定现有 `.mythscene` 文件或恢复快照。`--assert-stable` 在诊断副本中关闭启动动画，以便比较相同的静态画面。

## 动画制作

```sh
cargo run -p myth_editor --release --example animation_authoring_smoke
```

输出 `target/editor-animation-authoring-*.png`，覆盖 0/2/4 秒镜头、返回默认姿态、删除和撤销恢复，并比较实际场景视口像素。

## 灯光、材质与镜头

```sh
cargo run -p myth_editor --release --example workbench_smoke
```

该测试比较无照明、环境光、HDR IBL、阴影、曝光和连续 TAA 的画面，并检查材质像素、作者场景隔离和镜头宽高比。截图写入 `target/editor-workbench-*.png`。

## Showcase 画面对照

```sh
cargo run -p myth_editor --release --example showcase_parity
cargo run -p myth_editor --release --example showcase_remaining_parity
```

`showcase_parity` 比较 Portrait 和 Orrery 六套预设在独立演示、编辑器预览与保存重开后的画面，并检查连续帧的 TAA 和 MSAA。截图写入 `target/editor-showcase-parity/`。`showcase_remaining_parity` 检查其余四个演示模板，默认写入 `target/editor-showcase-remaining-parity/`。演示内容见 [演示工程指南](../../../docs/zh/editor/showcase-projects.md)。

## 行为组件手动测试

- 为两个对象分别添加同类型实例，改变其中一个参数；保存重开后 id 与参数应独立。
- 禁用一个实例再 Play，确认它不执行且仍可保存；重新启用后运行。
- 为目标制作平移动画、启用动作启动项，给相机添加 Follow Camera，确认 AfterAnimation 读取本帧姿态。
- 加入项目类型但不构建：场景仍能打开和保存，Viewport preview 提示跳过；Build 后 Play project 完整运行。
- 修改场景但不保存后 Play project，确认预览使用最新已 Apply 值；Stop 后未保存标记与作者状态仍在。
- 改坏 Rust 代码后 Build，确认错误出现在日志，作者场景不被替换；修复后重新 Build / Play。
- 正常暂停、单步、继续和停止；修改源码再次构建，无需重启编辑器。
