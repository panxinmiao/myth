# Render Graph：基于 SSA 的声明式渲染图

现代图形 API 赋予了开发者前所未有的 GPU 资源与同步控制能力。但这种控制是有代价的。一旦渲染器需要处理复杂的特效链，开发者很容易深陷于管理资源生命周期、内存屏障和瞬时内存分配的泥潭之中。

Myth Engine 的核心竞争力之一，就是内置了一个**基于 SSA（静态单赋值）的、严格的、声明式的渲染图编译器 (Render Dependency Graph, 简称 RDG)**。

## 1. 核心理念：严格的 SSA 架构

一个 RenderGraph 不应该只是一个用来共享纹理的 HashMap；它应该是一个**编译器**。

Myth 的 RDG 核心思想来源于编译器设计中的 **SSA (Static Single Assignment, 静态单赋值)**：*每个变量只被赋值一次*。在传统的渲染中，一个 Pass 可能会“绑定一个纹理并原位绘制修改它”。而在 Myth 的 SSA 架构中，逻辑资源（`TextureNodeId`）是严格不可变的。

**如何处理原位修改 (Read-Modify-Write)？**
我们引入了 **别名 (Aliasing)** 的概念：
当一个 Pass 需要修改纹理时，它会消费前一个逻辑版本并产生一个 **新的** 逻辑版本。图编译器理解这个拓扑链，并保证在物理层面，**它们指向同一块物理 GPU 内存**。

```rust
// 保留 attachment 内容的就地更新：新版本与旧版本共享 backing。
let surface = graph.add_pass("Overlay", |builder| {
    let target = builder.mutate_texture(surface, "Surface_With_Overlay");
    (OverlayNode { target }, target)
});

// 采样式全屏变换：input 与 output 必须是不同物理资源。
let post = graph.add_pass("Post_FX", |builder| {
    builder.read_texture(input);
    let output = builder.create_texture("Post_FX_Output", output_desc);
    (PostFxNode { input, output }, output)
});
```

`mutate_texture` 会声明旧版本 read 与新版本 write，并继承 descriptor 和物理
backing。`replace_texture` 也建立显式就地 alias，但表示不读取旧逻辑内容的完整覆盖。
两种版本链都必须保持线性：后续操作始终使用最新返回的 handle，不能从旧版本分叉。
若 Pass 一边采样 input、一边写入全屏结果，则必须像上例一样创建独立 output，不能
同时采样并挂载同一 backing 的两个版本。

## 2. 编译期优化与物理资源 Materialization

拓扑编译与物理工作被有意拆开。renderer-managed 帧的生命周期如下：

```mermaid
flowchart LR
    A[建图<br/>内建 Pass + hooks] --> B[拓扑编译<br/>fold / DPE / 排序 / 生命周期]
    B --> C[获取并 late-bind<br/>窗口或 headless target]
    C --> D[Materialize<br/>仅 DPE-live 资源]
    D --> E[Prepare + finalize]
    E --> F[录制命令]
    F --> G[Queue submit]
    G --> H[发布已提交状态<br/>after_submit hooks]
    H --> I[销毁 graph<br/>释放窗口 surface view]
    I --> J[窗口 present]
```

拓扑屏障只进行 CPU 工作，并在等待 swap-chain image 之前完成。如果 target
获取失败，本次 attempt 会在 transient materialization、Pass prepare、命令录制与
提交之前结束。Headless 帧遵循相同链路，但没有最后的窗口 present 操作。

所有 late external placeholder 绑定完成后，materialization 只为 DPE-live transient
root 分配资源，并把 root allocation 传播到它的显式 SSA 版本。存活的 lazy scene、
global、persistent 与 asset import 也按需解析；之后才会 prepare 存活 Pass。

renderer-managed graph 的编译屏障归 `FrameComposer` 所有。自定义 hook 可以声明
资源和 Pass，但若通过其 graph view 调用公开编译方法，会立即失败，从而避免遗漏
后续 hook 与内建 Pass。使用 `GraphStorage`、`FrameArena` 和 `RenderGraph::new`
创建的低层 standalone graph 仍保留公开 `compile_topology` 与 `compile` 权限；
其中 `compile` 只执行拓扑编译和 transient materialization，并不提交 Queue。编译是
one-shot 状态转换：即使是在跨过屏障后的 validation panic，也会使该 attempt 终结；
调用方必须丢弃 graph，而不能修改后重试。

建图阶段由 Pass 声明逻辑 read、write、alias 与资源 usage，拓扑编译再推导依赖和
执行顺序；命令录制只编码编译后存活的 Pass。`wgpu` 负责验证实际物理 usage 并执行
后端特定的资源状态转换；graph-aware prepare upload 则先依据 `BufferNodeId` 校验
逻辑 descriptor。本层不会手工生成 Vulkan / D3D barrier。

通过这种架构，引擎可以自动推导多项底层决策：

### 自动内存别名 (Memory Aliasing)

在复杂的后处理管线中，descriptor 兼容且生命周期不重叠的不可变逻辑资源可以
共享同一份瞬态 GPU allocation，从而降低 transient VRAM 峰值。外部资源、
不兼容资源或同时存活的资源仍会保持独立。

`COPY_DST` 采用有意保守的规则。带有该 usage 的 transient allocation 请求只能复用
帧开始时处于 idle 的 backing，因此两个独立 prepare-upload destination 不会在执行前
互相覆盖；跨帧复用仍然保留。稍后的纯 GPU buffer 请求则可在已上传 root 的执行
lifetime 结束后，安全复用兼容且具备 `COPY_DST` usage superset 的 backing；多出的
物理 usage 与 power-of-two padding 不会扩展该 buffer 的逻辑权限或范围。显式
`mutate` / `replace` SSA 版本仍共享同一 backing，而且所有 prepare copy 都先于执行，
因此这些版本不能作为 prepare-upload destination。

### 外部资源与 Prepare Upload

`import_external_texture` 和 `import_external_buffer` 是非 owning import。其
descriptor 是调用方对物理 backing 的声明，而传入的 `Tracked` 资源必须比 graph
存活更久。每个物理或重叠 backing 应只建立一个 canonical logical root，并通过
其 SSA handle 串联所有访问；相互独立的重复 import 会隐藏编译器无法推导的 hazard。
窗口 / headless 输出使用内部 late-bound 变体：先由逻辑 descriptor 参与拓扑编译，
再于 target 获取成功后、materialization 之前绑定当帧的精确 view。

Pass prepare 阶段通过 ID-addressed `PrepareContext::write_buffer` /
`with_buffer_write` 上传 RDG buffer。它要求当前 Pass 是该 version-0 逻辑节点的
producer，并在解析物理 backing 前校验逻辑 `COPY_DST`、alignment 与 range。`RdgQueueWrites`
仍是只能在 owner thread 使用的事务性 escape hatch，但仅用于 unmanaged 物理 buffer，
且只校验物理 destination。prepare 阶段对 RDG buffer 的 raw resolution 已限制为
crate-private，因此公开的自定义 Pass 无法把该 escape hatch 与池化 graph memory 组合。
默认情况下，两条路径的 staging copy 都属于 graph command buffer，会随未提交
attempt 一起丢弃。WebKit 兼容路径先保留有序的 CPU 数据，通过提交前检查后才将
这些写入交给 Queue。
`BufferUploadContext` 是独立的 persistent-cache warming 路径，其写入可能在
graph 中止后仍然生效。同一次 attempt 不得通过两种路径写入同一物理资源。

### 死节点剔除 (Dead Pass Elimination, DPE)

配置中禁用的 feature 通常不会在建图阶段被声明。DPE 会进一步移除已经声明、但无法
到达最新 terminal external output 且没有 `mark_side_effect` 的 Pass，以及只服务于
这些 dead branch 的依赖。被剔除的工作不会获得物理 transient allocation，也不会
进入 prepare 或 GPU 命令录制。

### 复用 Capacity 的逐帧编译

Myth 选择了**每帧重建 (per-frame rebuild)** 图的策略。
`FrameArena` 保存 Pass payload，保留的 `Vec` 与 `BinaryHeap` capacity 则降低
稳态帧的 allocator 流量。`compile_topology` 负责 DPE、基于 priority queue 的
拓扑排序、demand 收集和生命周期分析；物理 pool 获取在之后的 materialization
阶段完成。更大的帧仍可能扩容保留存储，而保守拓扑上界也包含
$O(V \log V)$ 的 priority-queue 项。历史 source commit `db254f49` 记录了
i9-9900K 上一个 synthetic 20-Pass `MockNode` 图的 build + `compile_topology`，
耗时约 1.6 µs；它不包含 materialization、prepare、command recording、submit 或
present。这个数字属于设计历史，而不是当前 release guarantee。

每个 `RenderGraph<'frame>` 都只是一次 frame attempt 的借用视图。每个
`ResourceNodeId` 都携带该 attempt 的 identity，绝不能缓存到下一帧。开始下一张图时，
`GraphStorage` 会清理上一次 attempt 并分配新 identity，但保留内部 capacity。
`FrameArena` 不会为 Pass payload 执行析构，因此 `PassNode` 可以持有 frame borrow、
`Copy` / no-`Drop` 数据，但不能持有需要析构的值。

### 排查未执行的 Pass 与帧耗时

执行渲染后，通过 `Renderer::latest_rdg_diagnostics()` 一起读取 `attempt_id()`、
`outcome()`、`phase()`、`live_passes()` 和 `queue_submitted()`。
Renderer 尚未初始化或尺寸为零时，诊断仍保留上一次 attempt 的结果。
窗口使用 `presented()` 另行记录提交后的 surface 操作。确认 GPU 已完成工作时，
需要 GPU 时间戳或读回证据。

- 已声明的 Pass 被 DPE 剔除时，检查输出是否有消费者，或者是否应通过
  `mark_side_effect` 声明真实的对外副作用。只有存活的 Pass 会执行
  `prepare` 和 `execute`。
- 应用需要在工作提交后执行回调时，可以使用 `after_submit`。Queue 接受命令后
  无法撤回。如果结果是 `PostSubmitPublicationFailed`，GPU 工作已经进入队列，
  受影响的逻辑历史或缓存可能仍需恢复。
- 对比 GPU-driven 变体时，记录每个提交族实际采用的 backend。
  `GpuDrivenMode::Off` 是默认的 CPU 直接提交路径。`Auto` 会对不同视图和
  绘制组选择 backend，`Required` 会将不支持的情况报告为失败的 attempt。

构建性能探针时启用 `rdg_bench_support`。从 `phase_elapsed_ns()` 读取 CPU 阶段耗时，
从 `latest_rdg_gpu_timings()` 读取异步的设备时间戳，两者分别统计。
GPU 采样默认关闭，并依赖适配器支持。按帧身份匹配采样，并单独记录跳过的 attempt。
比较版本时固定设置、场景、分辨率和设备。

## 3. 动态拓扑可视化

Myth 引擎支持在运行时 Dump 当前渲染图拓扑。下图是早期 High-Fidelity 管线的
历史截取，并非文档构建时实时生成；其中的 Pass 名称与序号也不代表当前 renderer
的权威结构。排查当前帧时应以运行时 Mermaid dump 为准。

*(注：单箭头 `-->` 代表逻辑数据依赖；双箭头 `==>` 只代表显式就地 SSA alias edge；
独立 transient root 之间的机会式 pool 复用不会显示在图中。)*

```mermaid
flowchart TD
    classDef alive fill:#2b3c5a,stroke:#4a6f9f,stroke-width:2px,color:#fff,rx:5,ry:5;
    classDef dead fill:#222,stroke:#555,stroke-width:2px,stroke-dasharray: 5 5,color:#777,rx:5,ry:5;
    classDef external_out fill:#5a2b3c,stroke:#9f4a6f,stroke-width:2px,color:#fff;
    classDef external_in fill:#3c5a2b,stroke:#6f9f4a,stroke-width:2px,color:#fff;
    P29(["UI_Pass"]):::alive
    subgraph Shadow ["Shadow"]
        direction TB
        P0(["Shadow_Pass"]):::alive
    end
    style Shadow fill:#ec489914,stroke:#ec4899,stroke-width:2px,stroke-dasharray: 5 5,color:#fff,rx:10,ry:10
    subgraph Scene ["Scene"]
        direction TB
        P1(["Pre_Pass"]):::alive
        P4(["Opaque_Pass"]):::alive
        P7(["Skybox_Pass"]):::alive
        P14(["Transparent_Pass"]):::alive
        subgraph SSAO_System ["SSAO_System"]
            direction TB
            P2(["SSAO_Raw"]):::alive
            P3(["SSAO_Blur"]):::alive
        end
        style SSAO_System fill:#3b82f614,stroke:#3b82f6,stroke-width:2px,stroke-dasharray: 5 5,color:#fff,rx:10,ry:10
        subgraph SSSS_System ["SSSS_System"]
            direction TB
            P5(["SSSS_Blur_H"]):::alive
            P6(["SSSS_Blur_V"]):::alive
        end
        style SSSS_System fill:#10b98114,stroke:#10b981,stroke-width:2px,stroke-dasharray: 5 5,color:#fff,rx:10,ry:10
        subgraph TAA_System ["TAA_System"]
            direction TB
            P8(["TAA_Resolve"]):::alive
            P9(["TAA_Save_History_Color"]):::alive
            P10(["TAA_Save_History_Depth"]):::alive
            P11(["CAS_Pass"]):::alive
        end
        style TAA_System fill:#8b5cf614,stroke:#8b5cf6,stroke-width:2px,stroke-dasharray: 5 5,color:#fff,rx:10,ry:10
        subgraph Transmission_Map ["Transmission_Map"]
            direction TB
            P12(["Copy_Texture_Pass"]):::alive
            P13(["Generate_Mipmap_Pass"]):::alive
        end
        style Transmission_Map fill:#ec489914,stroke:#ec4899,stroke-width:2px,stroke-dasharray: 5 5,color:#fff,rx:10,ry:10
    end
    style Scene fill:#ef444414,stroke:#ef4444,stroke-width:2px,stroke-dasharray: 5 5,color:#fff,rx:10,ry:10
    subgraph PostProcess ["PostProcess"]
        direction TB
        P27(["ToneMap_Pass"]):::alive
        P28(["FXAA_Pass"]):::alive
        subgraph Bloom_System ["Bloom_System"]
            direction TB
            P15(["Bloom_Extract"]):::alive
            P16(["Bloom_Downsample_1"]):::alive
            P17(["Bloom_Downsample_2"]):::alive
            P18(["Bloom_Downsample_3"]):::alive
            P19(["Bloom_Downsample_4"]):::alive
            P20(["Bloom_Downsample_5"]):::alive
            P21(["Bloom_Upsample_4"]):::alive
            P22(["Bloom_Upsample_3"]):::alive
            P23(["Bloom_Upsample_2"]):::alive
            P24(["Bloom_Upsample_1"]):::alive
            P25(["Bloom_Upsample_0"]):::alive
            P26(["Bloom_Composite"]):::alive
        end
        style Bloom_System fill:#06b6d414,stroke:#06b6d4,stroke-width:2px,stroke-dasharray: 5 5,color:#fff,rx:10,ry:10
    end
    style PostProcess fill:#8b5cf614,stroke:#8b5cf6,stroke-width:2px,stroke-dasharray: 5 5,color:#fff,rx:10,ry:10

    %% --- Data Flow (Edges) ---
    IN_13[\"TAA_History_Color_Read"\]:::external_in
    IN_14[\"TAA_History_Depth_Read"\]:::external_in
    OUT_16[/"TAA_History_Color_Write"/]:::external_out
    OUT_17[/"TAA_History_Depth_Write"/]:::external_out
    OUT_35[/"Surface_With_UI"/]:::external_out
    P0 -->|"Shadow_Array_Map"| P4;
    P0 -->|"Shadow_Array_Map"| P14;
    P1 -->|"Scene_Depth"| P2;
    P1 -->|"Scene_Depth"| P3;
    P1 -->|"Scene_Depth"| P4;
    P1 -->|"Scene_Depth"| P5;
    P1 -->|"Scene_Depth"| P6;
    P1 -->|"Scene_Depth"| P7;
    P1 -->|"Scene_Depth"| P8;
    P1 -->|"Scene_Depth"| P10;
    P1 -->|"Scene_Depth"| P14;
    P1 -->|"Scene_Normals"| P2;
    P1 -->|"Scene_Normals"| P3;
    P1 -->|"Scene_Normals"| P5;
    P1 -->|"Scene_Normals"| P6;
    P1 -->|"Feature_ID"| P5;
    P1 -->|"Feature_ID"| P6;
    P1 -->|"Velocity_Buffer"| P8;
    P2 -->|"SSAO_Raw_Tex"| P3;
    P3 -->|"SSAO_Output"| P4;
    P3 -->|"SSAO_Output"| P14;
    P4 -->|"Scene_Color_HDR"| P5;
    P4 -->|"Scene_Color_HDR"| P6;
    P4 -->|"Specular_MRT"| P6;
    P5 -->|"SSSS_Temp"| P6;
    P6 ==>|"Scene_Color_SSSS"| P7;
    P7 ==>|"Scene_Color_Skybox"| P8;
    IN_13 -.-> P8;
    IN_14 -.-> P8;
    P8 -->|"TAA_Resolved"| P9;
    P8 -->|"TAA_Resolved"| P11;
    P9 --> OUT_16;
    P10 --> OUT_17;
    P11 -->|"CAS_Output"| P12;
    P11 -->|"CAS_Output"| P14;
    P12 -->|"Transmission_Tex"| P13;
    P13 ==>|"Transmission_Tex_Mipmapped"| P14;
    P14 ==>|"Scene_Color_Transparent"| P15;
    P14 ==>|"Scene_Color_Transparent"| P26;
    P15 -->|"Bloom_Mip_0"| P16;
    P15 -->|"Bloom_Mip_0"| P25;
    P16 -->|"Bloom_Mip_1"| P17;
    P16 -->|"Bloom_Mip_1"| P24;
    P17 -->|"Bloom_Mip_2"| P18;
    P17 -->|"Bloom_Mip_2"| P23;
    P18 -->|"Bloom_Mip_3"| P19;
    P18 -->|"Bloom_Mip_3"| P22;
    P19 -->|"Bloom_Mip_4"| P20;
    P19 -->|"Bloom_Mip_4"| P21;
    P20 -->|"Bloom_Mip_5"| P21;
    P21 ==>|"Bloom_Up_4"| P22;
    P22 ==>|"Bloom_Up_3"| P23;
    P23 ==>|"Bloom_Up_2"| P24;
    P24 ==>|"Bloom_Up_1"| P25;
    P25 ==>|"Bloom_Up_0"| P26;
    P26 -->|"Scene_Color_Bloom"| P27;
    P27 -->|"LDR_Intermediate"| P28;
    P28 -->|"Surface_View"| P29;
    P29 --> OUT_35;
```

将复杂性交给编译器，把创造力还给渲染工程师。这就是 Myth RDG 的力量。

