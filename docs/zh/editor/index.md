# Myth Editor 使用指南

Myth Editor 是 Myth Engine 的原生桌面场景编辑器。它提供项目和素材管理、对象与材质编辑、灯光、动画、镜头预演，以及场景助手和 Rust Behavior 项目运行。

编辑器目前尚未支持 Web/WASM；这些网页是桌面应用的使用手册。第一次使用请从[快速开始](quick-start.md)进入。

## 按任务阅读

| 任务 | 指南 |
| --- | --- |
| 启动、认识界面、完成第一次保存 | [快速开始](quick-start.md)、[编辑与保存](editing-saving.md) |
| 创建工程、管理多场景与迁移项目 | [项目目录](projects.md) |
| 导航、选择、取景和操作对象 | [视口与相机](viewport.md)、[整体选择与编辑锁](object-groups.md) |
| 导入、复用和修复素材 | [素材库](asset-library.md)、[角色与动作库](character-library.md)、[依赖与恢复](resources-recovery.md) |
| 调整材质、灯光和画面 | [材质工作台](materials.md)、[渲染设置](render-settings.md) |
| 制作动作与镜头 | [动画与关键帧](animation.md)、[动画编排](sequences.md)、[镜头预演与视频导出](previs.md) |
| 用白模或文字描述制作场景 | [白模与摄影构图](greybox-photography.md)、[场景助手](agent.md) |
| 编写自己的运行逻辑 | [Rust 行为与项目运行](behavior-components.md) |
| 研究完整演示项目 | [演示工程](showcase-projects.md)、[Showcase 制作参考](showcase-authoring.md) |

## 文档归属

场景作者的操作说明和项目扩展教程集中维护在本站。编辑器内部架构、创作 API 实现约束、测试与验收命令位于应用源码旁的[开发文档](https://github.com/panxinmiao/myth/tree/main/demo_apps/editor/docs)。

场景文件和引擎资源的通用规则见[场景保存与资源管理](../guide/scene-io.md)。
