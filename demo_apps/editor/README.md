# Myth Editor

Myth Editor 是与引擎共享 Cargo workspace 的独立桌面场景编辑器。支持项目和多场景管理、素材与材质、灯光、动画和镜头预演、场景助手，以及 Rust Behavior 的独立宿主预览。当前面向原生桌面，尚未支持 Web/WASM。

## 启动

在仓库根目录执行：

```powershell
cargo run -p myth_editor --release
```

启动后通过 Projects 创建或打开工程。也可在命令末尾加 `-- "D:/MyProject"` 打开项目目录，或传入场景文件路径。视频导出另需 PATH 中的 ffmpeg（libx264）和 ffprobe。

## 文档入口

- [编辑器使用指南](../../docs/zh/editor/index.md)：项目、资源、动画、镜头与助手。
- [快速开始](../../docs/zh/editor/quick-start.md)：启动、界面与基本工作流。
- [Rust 行为与项目运行](../../docs/zh/editor/behavior-components.md)：编写和注册用户项目逻辑。
- [开发文档](docs/README.md)：内部架构、创作 API、测试与验收。
- [项目预览 SDK](crates/preview/README.md)与[白模来源和许可](third_party/blockout/README.md)。

使用手册随文档站点发布，开发说明随应用源码维护。
