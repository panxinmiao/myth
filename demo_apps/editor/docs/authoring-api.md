# 场景创作 API 与助手扩展

本页面向编辑器维护者。模型连接与使用方法见[场景助手指南](../../../docs/zh/editor/agent.md)。


`myth_editor::authoring` 提供独立于模型服务和 UI 的 CPU 编辑接口：

```rust
let page = myth_editor::authoring::query(&session.document, &query_request)?;
let proposal = myth_editor::authoring::prepare(&session, edit_request, &behavior_catalog)?;
```

编辑请求携带 `base_revision`、用户可读的 label 和一组 typed operations。引用使用已存在的稳定 ID，或同一批次较早的创建操作声明的 alias。后续批次使用返回的实际 `created_ids`，不把临时 alias 当作跨请求身份。

一次编辑请求最多包含 128 个操作，通用场景查询单页最多 100 项；动画检查使用独立的 32 项 / 64 KiB 上限，`inspect_behavior` 的完整实例检查和行为创建/配置数据也有 64 KiB 上限。`capabilities()`、`edit_request_schema()`、`query_request_schema()` 和 `animation_inspection_schema()` 提供机器可读的能力与 wire schema。Schema 描述结构；引用、四元数、材质类别、行为参数和动画绑定的最终有效性仍由引擎与领域操作校验。

整个批次在文档副本上执行。任何操作失败都不改变活动 session；成功时得到 `PreparedEdit`。编辑器随后负责资源加载、项目/场景身份、草稿与拖拽状态、最终 revision 检查，以及一次 Undo 安装。`PreparedEdit` 是进程内候选，不是接受外部完整文档替换的入口。

后续扩展应沿用同一条路径：先提供可单独测试的领域操作和明确单位、引用规则，再发布工具 schema，最后接入候选预览与审核。模型服务适配、工具调用、场景持久化和渲染观察分别承担各自职责，避免将某个模型供应商或固定场景模式变成引擎核心能力。

实现参考：

- [Typed authoring API](https://github.com/panxinmiao/myth/blob/main/demo_apps/editor/src/authoring/mod.rs)
- [操作 schema 与能力目录](https://github.com/panxinmiao/myth/blob/main/demo_apps/editor/src/authoring/schema.rs)
- [编辑器候选、版本检查与运行时安装](https://github.com/panxinmiao/myth/blob/main/demo_apps/editor/src/app/agent.rs)
- [动画绑定、轨道和关键帧分页](https://github.com/panxinmiao/myth/blob/main/demo_apps/editor/src/authoring/animation_inspection.rs)
- [隔离动画采样与运行时姿态查询](https://github.com/panxinmiao/myth/blob/main/demo_apps/editor/src/animation/inspection.rs)
- [动画观察身份、加载和恢复](https://github.com/panxinmiao/myth/blob/main/demo_apps/editor/src/app/agent/animation_inspection.rs)
- [模型调用与工具桥接](https://github.com/panxinmiao/myth/blob/main/demo_apps/editor/src/agent/mod.rs)
- [确定性场景创作回归用例](https://github.com/panxinmiao/myth/blob/main/demo_apps/editor/tests/agent_authoring.rs)
