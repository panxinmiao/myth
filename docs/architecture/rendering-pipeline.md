# Render Paths & Frame Composer

Before diving into the internals of the Render Graph, understanding Myth's **render paths** and **frame composer** helps you build a global picture: which stages assemble a frame, and in what order.

## 1. Two Render Paths

The engine selects a render path via `RendererSettings` when creating an `App`:

```rust
App::new()
    .with_title("My App")
    .with_settings(RendererSettings {
        path: RenderPath::HighFidelity,
        ..Default::default()
    })
    .run::<MyApp>()
```

| Render Path | Role | Use Case |
| :--- | :--- | :--- |
| `RenderPath::HighFidelity` | Full PBR + post-processing + screen-space FX + 3DGS pipeline | Desktop / high-end devices needing Bloom, SSAO, SSR, SSGI, TAA, 3DGS, etc. |
| `RenderPath::BasicForward` | Minimal forward rendering | Low-end devices, mobile, basic shading only |

::: warning Feature Dependencies
Most advanced features (Bloom, SSAO, SSR, SSGI, SSSS, TAA, 3DGS) depend on the `HighFidelity` path. If a post-processing effect "doesn't work," first confirm the render path is set correctly.
:::

## 2. High-Fidelity Frame Composition Order

The following diagram shows the simplified main-colour path and the relative
order assembled by `FrameComposer`. Optional stages and side branches such as
SSGI, SSR, transmission copy, world-marker overlays, and the debug-view
override are omitted. Every included stage declares its resource dependencies
to the Render Graph, which schedules them uniformly:

```mermaid
flowchart LR
    A[Shadow Pass] --> B[Pre Pass<br/>Depth/Normals]
    B --> C[SSAO]
    C --> D[Opaque Pass]
    D --> E[SSSS<br/>Subsurface]
    E --> F[Skybox / Procedural Sky]
    F --> G[TAA / CAS]
    G --> H[3DGS<br/>Gaussian Splatting]
    H --> I[Transparent Pass]
    I --> J[BeforePostProcess hooks]
    J --> K[Bloom]
    K --> L[Tone Mapping]
    L --> M[FXAA]
    M --> N[Present Pass]
    M -.-> Q[Optional one-shot capture target]
    N --> O[Built-in terminal overlays]
    O --> P[AfterPostProcess hooks]
```

The lower-cost path has a separate, shorter contract:

```mermaid
flowchart LR
    A[Shadow / sky preparation] --> B[SimpleForward<br/>surface-format LDR]
    B --> C[BeforePostProcess hooks]
    C --> D[Present Pass]
    C -.-> G[Optional one-shot capture target]
    D --> E[Built-in terminal overlays]
    E --> F[AfterPostProcess hooks]
```

Key points per stage:

- **Shadow Pass:** Generates Cascaded Shadow Maps (CSM) for shadow-casting directional lights, and separate shadows for spot lights.
- **Pre Pass:** Writes scene depth, normals, and velocity buffers ahead of time, reused by screen-space effects like SSAO, SSSS, and TAA.
- **Opaque Pass:** The main shading stage for PBR opaque geometry. It shades local lights through the classic loop or clustered lists according to the effective `ClusteredShadingMode`.
- **SSSS:** Screen-space subsurface scattering, depending on Pre Pass normals and Feature ID.
- **3DGS:** Gaussian splatting reads the opaque depth buffer for correct occlusion against traditional geometry (present only when the `3dgs` feature is enabled).
- **BeforePostProcess:** Receives HDR scene colour on HighFidelity. On
  BasicForward it receives the completed surface-format LDR colour; that path
  initially publishes no sampleable depth or Hi-Z.
- **Bloom → Tone Mapping → FXAA:** The HighFidelity HDR-to-LDR post-processing chain.
- **Present → AfterPostProcess:** Present wires the latest LDR colour to the
  windowed or headless output. After hooks then mutate `surface_out` for UI or
  overlays. The optional one-shot frame capture branches before terminal
  overlays and After hooks, so those additions are not part of that capture.

::: tip Automatic Culling
Not all of these stages run every frame. Configuration-disabled effects such as SSAO are normally omitted while the graph is built. DPE additionally removes already-declared branches that neither reach a terminal output nor carry an explicit side effect; omitted or culled work receives no transient materialization, preparation, or command recording. See [Render Graph](/architecture/render-graph).
:::

## 3. Injecting Custom Stages

The frame composer provides a **hook system** that lets you insert custom Render Graph nodes between standard stages without modifying engine source:

```rust
// Insert a custom full-screen effect before post-processing
composer
    .add_custom_pass(HookStage::BeforePostProcess, move |graph, blackboard| {
        // Declare passes on `graph`, then publish the newest SSA cursor.
        let Some(scene_color) = blackboard.scene_color else {
            return blackboard;
        };
        let new_color = graph.add_pass("My_Post_FX", |builder| {
            builder.read_texture(scene_color);
            // Precompute a descriptor matching this hook stage and render path.
            let out = builder.create_texture("Scene_Color_MyPostFx", post_output_desc);
            (MyPostFxNode { input: scene_color, output: out }, out)
        });
        GraphBlackboard { scene_color: Some(new_color), ..blackboard }
    })
    .render();
```

Hooks run while the graph is being built. They may add resources and passes,
but `FrameComposer` retains compilation authority until every hook and built-in
pass has returned. Use `scene_color` from `BeforePostProcess`; use
`surface_out` from `AfterPostProcess`. Cross-path Before hooks must handle
`scene_depth` and `scene_hiz` being absent. See [Custom Shaders & Post FX](/advanced/custom-shader).

## Next Steps

- Go deep into the compiler internals → [Render Graph](/architecture/render-graph)
- Configure post-processing effects → [Post-Processing & Screen-Space FX](/advanced/post-processing)
