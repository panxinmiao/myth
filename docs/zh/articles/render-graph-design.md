---
title: 构建基于 SSA 的声明式渲染图
description: 通过叠加层与可选模糊示例，了解 Myth 渲染图的资源版本、死 Pass 剔除与临时资源复用。
date: 2026-04-01
author: Myth Engine
---

# 构建基于 SSA 的声明式渲染图

渲染效果需要声明读取和写入的资源。Myth 的渲染依赖图（RDG）根据这些声明安排
GPU 工作顺序和临时资源分配。图使用静态单赋值（SSA），每个写入的逻辑资源版本
只有一个生产者。Pass 之间传递的句柄让编译器看到数据依赖。

## 叠加层与后处理示例

假设叠加层直接画到当前颜色附件，之后的后处理 Pass 对绘制结果采样。叠加层使用
`mutate_texture` 加载附件原有内容，并在同一份物理资源上生成一个新的逻辑版本。
后处理读取最新版本，再创建独立的输出纹理。

```rust
let with_overlay = graph.add_pass("Overlay", |builder| {
    let target = builder.mutate_texture(scene_color, "Scene_With_Overlay");
    (OverlayNode { target }, target)
});

let filtered = graph.add_pass("Color_Filter", |builder| {
    builder.read_texture(with_overlay);
    let output = builder.create_texture("Filtered_Color", filter_output_desc);
    (ColorFilterNode { input: with_overlay, output }, output)
});
```

图由此得知，叠加层依赖 `scene_color` 的生产者，滤镜依赖叠加层。后续 Pass 可以
继续消费 `filtered`。一连串就地更新应始终传递最新句柄。同一个 Pass 如果既采样纹理
又写入附件，两者需要使用独立的物理资源。

## 可选效果与死 Pass 剔除

假设应用可以用原场景颜色或模糊后的颜色作为 UI 背景。合成 Pass 每帧读取合适的
句柄。下面的简图展示启用模糊时的依赖。

```mermaid
flowchart LR
    Scene["场景颜色"] --> H["横向模糊"]
    H -->|"模糊中间结果"| V["纵向模糊"]
    V -->|"模糊后的场景"| UI["合成 UI"]
    UI --> Output["帧输出"]
```

合成 Pass 直接读取原场景颜色时，模糊 Pass 就没有消费者。如果应用声明了这些 Pass，
且它们既无其他存活消费者也无可观测副作用，死 Pass 剔除会跳过它们的临时资源分配、
准备和命令录制。写入外部目标可使生产者保留。对于图无法推断的其他可观测副作用，
使用 `mark_side_effect` 显式声明。

为多 Pass 效果中的中间结果分别声明资源，图就能将它们的生命周期与其他临时资源比较。
例如，模糊中间纹理的最后一次读取结束后，后续效果可在描述符兼容时复用同一份池中分配。
这是生命周期不重叠的资源之间的复用。叠加层的例子则是在同一资源链中显式共用两个版本的
物理资源。

## 逐帧声明与扩展

渲染器每帧根据视图和设置描述需要执行的工作。帧间复用的存储容量可减少分配，图更大时
仍可能扩容。拓扑编译选择存活的 Pass，确定执行顺序和所需的逻辑资源。资源实例化随后
取得物理资源，Prepare 阶段解析实际资源，最后录制 GPU 命令。由渲染器管理的图在
内置声明与应用钩子都执行完后，由帧合成器编译。

图句柄只属于当前渲染尝试。持久资源由应用或渲染器持有，每帧将其句柄导入图。
通过 `FrameComposer::add_custom_pass` 在现有帧中插入 Pass，再通过钩子的
`GraphBlackboard` 发布输出，后续阶段就能继续使用它。
[自定义阶段示例](/zh/architecture/rendering-pipeline#_3-在合成流程中注入自定义阶段)
展示了如何在 `HookStage::BeforePostProcess` 更新场景颜色。

上传规则、诊断和拓扑查看方式参见[渲染图参考](/zh/architecture/render-graph)。
