# 渲染路径与帧合成

渲染路径决定 `FrameComposer` 可以组装哪些 GPU 阶段，以及各视图可以使用哪些效果。

世界更新、提取和相机共享的边界见[三阶段架构](./three-stage-frame.md)。

## 1. 两条渲染路径

创建 Rust `App` 时，可通过 `RendererSettings` 选择渲染路径。默认使用 `HighFidelity`。

```rust
App::new()
    .with_title("My App")
    .with_settings(RendererSettings {
        path: RenderPath::HighFidelity,
        ..Default::default()
    })
    .run::<MyApp>()
```

| 渲染路径 | 适用场景 |
| :--- | :--- |
| `RenderPath::HighFidelity` | 需要 HDR、色调映射、Bloom、屏幕空间光照与反射、TAA，或启用 `3dgs` 后使用高斯渲染 |
| `RenderPath::BasicForward` | 需要 LDR 前向渲染、PBR 材质、灯光和阴影 |

两条路径都支持硬件 MSAA。通过 `Camera::aa_mode` 可为各相机设置抗锯齿方式。

## 2. 高保真帧的合成顺序

下图展示 `FrameComposer` 组装的简化主颜色路径及各阶段相对顺序。SSGI、SSR、
transmission copy、world-marker overlay、debug-view override 等可选阶段或旁路未在
图中展开。图中每个阶段都会向 Render Graph 声明资源依赖，由编译器统一调度：

```mermaid
flowchart LR
    A[Shadow Pass<br/>阴影] --> B[Pre Pass<br/>深度/法线预处理]
    B --> C[SSAO]
    C --> D[Opaque Pass<br/>不透明几何]
    D --> E[SSSS<br/>次表面散射]
    E --> F[Skybox / 程序化天空]
    F --> G[TAA / CAS]
    G --> H[3DGS<br/>高斯溅射]
    H --> I[Transparent Pass<br/>透明几何]
    I --> J[BeforePostProcess 钩子]
    J --> K[Bloom]
    K --> L[Tone Mapping<br/>色调映射]
    L --> M[FXAA]
    M --> N[Present Pass]
    M -.-> Q[可选的一次性捕获目标]
    N --> O[内建末端 Overlay]
    O --> P[AfterPostProcess 钩子]
```

低开销路径具有独立且更短的契约：

```mermaid
flowchart LR
    A[阴影 / 天空准备] --> B[SimpleForward<br/>surface-format LDR]
    B --> C[BeforePostProcess 钩子]
    C --> D[Present Pass]
    C -.-> G[可选的一次性捕获目标]
    D --> E[内建末端 Overlay]
    E --> F[AfterPostProcess 钩子]
```

各阶段要点：

- **Shadow Pass：** 为投射阴影的方向光生成级联阴影贴图 (CSM)，聚光灯生成独立阴影。
- **Pre Pass：** 提前写入场景深度、法线与速度缓冲，供 SSAO、SSSS、TAA 等屏幕空间特效复用。
- **Opaque Pass：** PBR 不透明几何的主着色阶段；它根据 effective `ClusteredShadingMode`，通过 classic loop 或 clustered list 处理 local light。
- **SSSS：** 基于屏幕空间的次表面散射，依赖 Pre Pass 的法线与 Feature ID。
- **3DGS：** 高斯溅射读取不透明深度缓冲，实现与传统几何的正确遮挡（仅在启用 `3dgs` 特性时存在）。
- **BeforePostProcess：** 在 HighFidelity 中接收 HDR 场景颜色；在
  BasicForward 中接收已经完成的 surface-format LDR 颜色，且后者初始不发布
  可采样 depth 或 Hi-Z。
- **Bloom → Tone Mapping → FXAA：** HighFidelity 的 HDR 到 LDR 后处理链。
- **Present → AfterPostProcess：** Present 将最新 LDR 颜色接到窗口或 headless
  输出，After 钩子再通过 `surface_out` 注入 UI / overlay。可选的一次性帧捕获在
  末端 overlay 和 After 钩子之前分支，因此不会包含这些后续内容。

::: tip 自动剔除
上述阶段并非每帧全部执行。配置中禁用的特效（例如 SSAO）通常在建图时直接省略。DPE 还会移除既无法到达 terminal output、也没有显式 side effect 的已声明分支；被省略或剔除的工作不会进入 transient materialization、prepare 或 command recording。详见 [Render Graph 渲染图](/zh/architecture/render-graph)。
:::

## 3. 在合成流程中注入自定义阶段

帧合成器提供了**钩子系统 (Hook System)**，允许你在标准阶段之间插入自定义的 Render Graph 节点，而无需修改引擎源码：

```rust
// 在后处理之前插入自定义全屏特效
composer
    .add_custom_pass(HookStage::BeforePostProcess, move |graph, blackboard| {
        // 在 graph 中声明 Pass，然后发布最新的 SSA cursor。
        let Some(scene_color) = blackboard.scene_color else {
            return blackboard;
        };
        let new_color = graph.add_pass("My_Post_FX", |builder| {
            builder.read_texture(scene_color);
            // 预先构造与当前钩子阶段、渲染路径匹配的 descriptor。
            let out = builder.create_texture("Scene_Color_MyPostFx", post_output_desc);
            (MyPostFxNode { input: scene_color, output: out }, out)
        });
        GraphBlackboard { scene_color: Some(new_color), ..blackboard }
    })
    .render();
```

钩子在建图阶段运行：它们可以声明资源和 Pass，但必须返回更新后的
`GraphBlackboard`；只有等所有钩子和内建 Pass 都返回后，`FrameComposer` 才会
统一编译。在 `BeforePostProcess` 使用 `scene_color`，在
`AfterPostProcess` 使用 `surface_out`。跨渲染路径的 Before 钩子必须允许
`scene_depth` 与 `scene_hiz` 不存在。详见 [自定义 Shader 与后处理](/zh/advanced/custom-shader)。

## 下一步

- 深入编译器底层 → [Render Graph 渲染图](/zh/architecture/render-graph)
- 配置各项后处理特效 → [后处理与屏幕空间特效](/zh/advanced/post-processing)
