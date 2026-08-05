# Gaussian Runtime 架构

Myth 将 3D Gaussian Splatting 作为独立渲染域接入传统 PBR 管线。运行时同时支持完整驻留的静态资产、PlayCanvas Streamed SOG 和 Myth Gaussian Stream（MGS），并让它们复用相同的 GPU preprocess、排序、合成与资源预算机制。

当前公共边界专注于 Gaussian runtime。Myth 会在第二种神经表示真正接入后，再从多个实现中提炼通用神经渲染 API，避免过早固定并不存在的共同模型。

## 1. 设计边界

格式语义、CPU 内存编码和 GPU 执行策略是三个独立的变化轴：

- 格式适配器负责解析、验证和坐标/属性转换。
- `GaussianAsset` 提供统一语义和分页接口，但允许页面保留适合来源格式的紧凑编码。
- renderer 根据页面编码选择 GPU preprocess，并把当前视图需要的 splats 放入共享工作集。
- 静态资产和流式资产共享 GPU 路径，但拥有不同的 CPU 生命周期。

```mermaid
flowchart TB
    A["PLY · NPZ · SPZ"] --> B["MythPackedV1 pages"]
    C["Static SOG v2"] --> D["CodebookQ16 pages"]
    B --> E["GaussianAsset<br/>metadata + encoding-aware pages"]
    D --> E
    F["Streamed SOG manifest"] --> G["camera LOD + CPU chunk cache"]
    G --> H["streamed CodebookQ16 pages"]
    O["MGS manifest<br/>Loose 或 Packed Range transport"] --> P["camera demand + decoded-page cache"]
    P --> Q["MythPackedV1 或 CodebookQ16 pages"]
    E --> I["GaussianRenderDomain<br/>persistent GPU source residency"]
    H --> I
    Q --> I
    J["PersistentRenderWorld<br/>handle · visibility · transform"] --> I
    I --> K["GPU preprocess"]
    K --> L["per-view workset<br/>global sort + indirect draw"]
    M["Voxel collision companion"] --> N["CollisionQuery · WalkControls"]
```

## 2. 资产与物理编码

`GaussianAsset` 保存点数、包围盒、SH degree、渲染设置和有序页面。它不是要求所有文件格式展开成同一种结构的“最大公分母”。

- 作为源资产直接加载时，PLY、NPZ 和 SPZ 使用 `MythPackedV1`，按实际 SH degree
  保存紧凑几何与外观数据。
- 静态和流式 SOG 使用 `CodebookQ16`，保留量化属性、codebook 和 SH palette 的共享关系。
- MGS `0.10` 使用严格、带 codec tag 的 Page payload，并要求每个 Representation
  提供保守的完整有限支撑边界。运行时因此可以裁剪当前选中的 LOD，而不必保留
  Region 各级边界的宽泛并集。`myth-packed-v1`
  直接映射到 `MythPackedV1`；`myth-block-position-q16-v1` 由 Myth-native
  LOD 逐 Page 选择，以 `myth-packed-v1` fallback，并解码到同一运行时布局；
  `myth-codebook-q16-v1` Page 与 table payload 解码为 `CodebookQ16`。
  Page codec、无损 Resource encoding 与 Loose/Packed transport 是彼此独立的
  契约。`codebook-q16-page-rans-v1`（`CodebookQ16PageRansV1`）只能编码
  Codebook-Q16 Page geometry；`codebook-q16-table-rans-v1`
  （`CodebookQ16TableRansV1`）只能编码 `myth-codebook-q16-v1` SharedTable
  所拥有的 coefficient Resource。Runtime 只根据已经验证的 owner context 选择
  Native rANS decoder，并分别绑定 Page 的 `splatCount`/`shDegree` 或 SharedTable 的
  `entryCount`/`shDegree`。任何 generic Resource 或错配 context 都会被拒绝。
  Page-rANS 使用 current-only 的 `MGSNPA13` v13 envelope、固定 74-byte header 与
  17 或 19 条依赖有序的 semantic stream。两种 Native encoding 都会在进入既有
  parser 前精确恢复 canonical bytes，因此 runtime Page、table 与 GPU layout 不变。
  Table-rANS v1 的 header byte 10 选择一套完整的整表 transform：`0` 是可逆
  wrapping-byte RGB chain `[R, G-R, B-G]`，`1` 是 absolute `[R, G, B]`；byte 11
  必须为 reserved zero。Authoring 会构造两套完整 framed stream catalog，在每套中
  逐 plane 选择 predictor/raw/rANS14，再存储较短的整表结果；完全同大小时 RGB-chain
  获胜。Runtime 会拒绝未知 selector，不保留单独的 legacy 路径。
- MGS 仍是仅支持当前 Schema 的预发布格式。Runtime 只接受 `0.10`；Schema 0.9
  及所有更早资产都会被拒绝，且不提供 migration 或 compatibility path。Schema
  变化后必须用当前 toolchain 重新 cook 资产。
- 展开的 `GaussianCloud` 是纯 CPU reference DTO，不会直接进入运行时页面模型。已有 covariance 数据必须显式调用 `GaussianCloud::try_pack_myth_packed_v1()`；该适配器会分解 covariance 并量化结果。新的程序化数据生产者应使用 `GaussianPackedV1Builder` 直接构造 `MythPackedV1`。

正常加载路径不会先构造完整展开数据再重新压缩。`GaussianAsset::expand_for_reference()` 会显著增加 CPU 内存，只适合导出、调试或一致性验证。

SOG v2 source semantics 由 PlayCanvas
[格式规范](https://developer.playcanvas.com/user-manual/gaussian-splatting/formats/sog/)
定义。MGS Page/table 是 Myth 独立设计的 repack，不是 SOG wire 格式，也不
代表 PlayCanvas 的认可或背书。SplatTransform 的
[MIT 许可证](https://raw.githubusercontent.com/playcanvas/splat-transform/main/LICENSE)
不会授予转换后场景内容的使用权；资产许可始终是独立的 Package 与部署职责。

Schema 0.10 在既有 MGS-native SharedTable rANS 旁正式加入 MGS-native Page rANS。
它们仍是针对不同 context 的专用 encoding，而不是为全部 MGS Resource 固定一种
压缩器。未来仍可加入新 encoding，但必须保留独立 Page/Range 访问，并通过相同的
Native/WASM 体积、decode 时间、峰值 memory 与确定性 authoring 门槛。

页面是 CPU 资产和 GPU source residency 之间的传输单位，不是独立透明度层。满足设备限制的小型静态资产可以合并物理驻留单元，以保留低开销快速路径。

## 3. Render World、驻留与逐视图工作集

`PersistentRenderWorld` 只保存 Gaussian 实例的 handle、visibility 和 world transform。资产内容与 GPU buffer 由 renderer-owned `GaussianRenderDomain` 管理，因此场景仍是实例状态的唯一权威，Render World 不需要持有资产副本。

紧凑 source pages 跨帧驻留在 GPU。上传与驱逐受 `RendererSettings::gaussian_residency` 控制；只有成功提交的帧才会发布新的驻留状态。失败或放弃的 render-graph attempt 不会改变持久状态。

同一视图中合成语义兼容的实例共享 `GaussianViewWorkset`。renderer 对工作集进行一次逐点全局排序和一次 indirect draw，从而正确处理来自不同页面或实例、空间上相互穿插的 splats。工作集是相机相关的 RDG transient 资源，不会进入持久 Render World。

`RendererSettings::gaussian_workset` 设置应用希望使用的逐视图上限；最终容量还会与真实设备限制相交。因此，运行时可加载的资产点数与单帧可 preprocess、排序和绘制的点数是两个不同概念。

应用可通过以下只读快照观察最近一次成功提交的状态：

- `Renderer::gaussian_residency_stats()`：持久 source residency、miss、upload、defer 与 eviction。
- `Renderer::gaussian_workset_stats()`：候选点、选择点、设备容量、丢弃量与利用率。

对于 MGS，`AssetServer::myth_gaussian_stream_snapshot()` 只公开 immutable 的
transport/cache 状态与 RAII demand 聚合工作量；展示状态由 renderer 持有。
`Renderer::gaussian_streaming_presentation_stats()` 会统一 MGS 与 Streamed SOG，
并按已成功提交的 scene-instance Region 提供 active、desired、中间 Representation、
CPU/GPU readiness、首次提交绘制帧，以及
`LoadingInitial`、`UploadingInitial`、`Recovering`、`Refining`、`SingleLevel`、
`PinnedCoarsest` 或 `Settled` 生命周期。恢复期间，`active()` 表示实际提交的完整
fallback（若存在），`transition_target()` 则表示正在恢复的 closure。这些是
queue-submission 边界事实，不是阻塞式 GPU completion 或可见像素查询。

## 4. 静态与流式生命周期

静态 PLY、NPZ、SPZ 和 SOG 在加载完成后由 CPU 完整持有。GPU pages 可以按预算逐帧上传和回收，但这不会把静态资产变成网络或空间 LOD 流式资产。

PlayCanvas Streamed SOG 使用独立的 out-of-core 生命周期：

1. `lod-meta.json` 建立顶层语义资产，并加载 environment 与各叶节点的最粗可绘制数据。
2. 顶层 handle 在 bootstrap 完成后进入 loaded；更细 LOD 继续由相机需求驱动。
3. 完整 chunk 在受限并发与 CPU cache budget 下获取、解码和复用。
4. renderer 根据视锥、距离、FOV 和场景预算选择叶 LOD。
5. 新 LOD 的 GPU pages 完整驻留前，运行时继续绘制同一叶节点的旧层级，避免切换期间出现空洞。

Streamed SOG 的 manifest `offset/count` 表示解码后的 splat 区间，不是 HTTP byte range。一个 chunk 的多个叶/LOD 区间共享同一组物理页面和外观表。

`AssetServer::set_gaussian_streaming_resource_policy()` 的 Streamed SOG
子策略控制 decoded chunk cache 与 logical chunk 并发；几何 LOD 与场景
splat budget 由 `RendererSettings::gaussian_lod` 控制。
`StreamedSogSnapshot::stats()` 提供 fetch、decode、cache、失败和取消等累计信息。

MGS 是 Myth 格式无关的 out-of-core 契约。经过验证的
`Region → Representation → Span → Page` 图保留空间与 LOD 结构，但不会把源
chunk 名称暴露给 renderer。Loose MGS 使用独立 immutable resource；Packed
`.mgs` 则把同一组 resource 绑定到经过认证的 HTTP byte range。AssetServer 为单个
Representation closure 创建 immutable、可 clone 的 RAII demand；最后一个 lease
释放后，其解码 Page 才重新具备 cache eviction 资格。Renderer 按 scene、camera、
instance 与 Region 持有 active/target，在完整 target 解码并通过 zero-dispatch 上传时
继续绘制和保护旧 closure；只有成功 queue submission 后验证完整 GPU residency，
才原子发布 target。任一 Page 缺失时都不会绘制不完整 Representation。重叠 demand
closure 的 table、解码 Page 与 GPU residency 仍按 source/Page identity 做物理去重。

标准 renderer 会结合相机和有效的 scene/device splat budget，为 Streamed SOG
与 MGS 自动规划需求。两者的源 transport 和 CPU cache 相互独立，但选中页面会
进入同一套 GPU residency 与全局 workset。实例默认使用
`GaussianLodConstraint::Progressive`：新可见 Region 先显示最粗的已制作
Representation，随后每次原子切换只向更细一级推进；`Adaptive` 会直接追踪相机
最优层级，`CoarsestOnly` 会锁定具有独立 selection 的流。降级可一次收敛，只有
单层的 MGS 自然只进行一次切换。

MGS 的逻辑 selection 已由 view/instance 持有。共享同一 handle 的两个节点可以分别
使用 `Adaptive`、`Progressive` 或 `CoarsestOnly`，两个 camera 也可以持有不同的
active 层级；这种独立性不会复制物理数据，重叠的 Representation closure 仍共享同一
组解码与 GPU-resident Page。隐藏或删除的实例会立即释放当前 view lease，长期未使用
view 的状态则受 runtime TTL 限制。

## 5. 混合渲染

Gaussian pass 读取不透明几何阶段的深度缓冲，并在 Bloom、Tone Mapping 等后处理之前完成合成。传统网格和 Gaussian 因而共享相同的深度与最终色彩管线。

资产的 `GaussianAppearanceEncoding::{Gamma22, Linear}` 只描述拟合颜色的来源编码；视图通过 `GaussianCompositingDomain` 独立选择混合语义。默认 `ReferenceEncoded` 把所有实例转换到 gamma-2.2 域，在一次全局排序中混合，再将完整 Gaussian 层解析为 linear premultiplied HDR。`LinearLight` 则在 preprocess 中逐 splat 转为 scene-linear，供 HDR、雾和 Relighting 使用。

混合域是逐视图契约，而不是逐资产 workset 分类。因此两种模式都保持一个工作集、一次点级全局排序和一次间接绘制；不会恢复按颜色空间拆分、丢失跨资产顺序的旧路径。`ReferenceEncoded` 的保证限定在 Gaussian 层内，任意 HDR 背景下的严格 display-referred 合成需要更晚的背景感知 resolve。

## 6. Relighting 的独立代理边界

Relighting companion 是普通 glTF/GLB 网格，而不是 Gaussian 页面编码。Scene 只记录哪些 mesh node 属于代理；这些节点由独立 RDG pass 使用标准 PhysicalMaterial、灯光、IBL 与阴影渲染为 screen-aligned linear HDR + coverage，再在 Gaussian 层解析到 linear premultiplied HDR 后进行调制。它不会改变 Gaussian 资产、页面驻留或全局排序身份。

Relighting 关闭、强度为零或没有可绘制代理时，RDG 不创建代理 pass、render target 或 Relighting composite 变体。代理与 Gaussian 的 URI、变换和语义配对属于更高层的场景或资产包职责。

## 7. Voxel 与 Walk 的独立边界

Walk 碰撞不是另一种 Gaussian 页面编码。PlayCanvas/SplatTransform voxel 1.1 companion 被加载为独立的 `VoxelCollisionAsset`，保留压缩 sparse voxel octree，并通过 `CollisionQuery`、`CharacterCollisionQuery` 和 `WalkControls` 使用。

voxel 数据位于 PlayCanvas render frame。应用应按 `Gaussian node transform * playcanvas_voxel_to_gaussian_render_local_transform()` 的顺序组合变换；该 companion adapter 直接进入与渲染共享的 canonical render-local，不依赖资产解码时使用的 source basis。当前角色碰撞只接受 uniform scale、无 shear 且保持竖直轴的变换，以维持 sphere/capsule 查询语义。

这种分离使视觉资产、相机相关 Gaussian 工作集和导航碰撞拥有各自的生命周期，也允许应用替换控制器或碰撞来源，而不改变 Gaussian 资源模型。

## 8. 扩展原则

未来能力应建立在当前稳定边界上：

- 新文件格式可以提供新的页面编码，而不必改变场景 API。
- Relighting proxy 可以独立演进，而不改变流式身份模型。
- 离线工具可以打包 voxel 与 Relighting companion，并在不改变运行时选择语义
  的前提下增加新的 page codec；authoring provider 与质量策略属于独立的
  [Myth Gaussian Toolchain](https://panxinmiao.github.io/myth-gaussian-toolchain/zh/)。
- 第二种神经表示应先作为真实实现接入，再判断哪些 residency、相机准备、时域状态和合成接口值得上升为通用抽象。

## 相关文档

- 加载和配置 Gaussian 资产 → [3DGS 融合渲染](/zh/advanced/3dgs-integration)
- 构建和部署 MGS 与 Gaussian Package → [Myth Gaussian](https://panxinmiao.github.io/myth-gaussian-toolchain/zh/)
- 了解持久场景与帧合成 → [渲染路径与帧合成](/zh/architecture/rendering-pipeline)
- 了解逐帧资源依赖 → [Render Graph 渲染图](/zh/architecture/render-graph)
