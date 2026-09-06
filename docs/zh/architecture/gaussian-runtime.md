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
    M["Legacy PlayCanvas voxel<br/>实验性 MCS range snapshot"] --> N["CharacterCollisionQuery<br/>coverage-driven Walk"]
```

## 2. 资产与 Runtime Page

`GaussianAsset` 保存点数、bounds、SH degree、渲染设置和有序 Page。它不是强迫所有 source 展开成同一种结构的“最大公分母”。

- 直接加载 PLY、NPZ 与 SPZ 会生成紧凑的 `MythPackedV1` Runtime Page。SPZ v4 degree-4 资产会保留并渲染全部 25 个 SH 系数；其他源格式继续遵循各自声明的 SH 约束。
- 静态和流式 SOG 使用 `CodebookQ16` Runtime Page，保留源数据中量化后的共享关系。
- MGS 将经过验证的 Region 与 Representation 绑定到紧凑 Runtime Page。Representation bounds 允许 Runtime 在所选 LOD 上裁剪；resource decoder 则恢复既有 GPU 路径所需的 canonical Page/table 数据。
- 展开的 `GaussianCloud` 是 CPU reference DTO。它只能通过显式 `GaussianCloud::try_pack_myth_packed_v1()` adapter 进入 Runtime model；新的程序化 producer 应优先使用 `GaussianPackedV1Builder`。

正常加载路径不会先展开完整 source 再重新压缩。`GaussianAsset::expand_for_reference()` 会显著增加 CPU 内存，适用于导出、调试和 conformance 工作，而不是渲染或逐帧路径。

MGS Page codec、resource encoding 与 Loose/Packed transport 是有意相互独立的格式契约。Runtime 只会在 manifest 与 owner context 通过验证后分发 decoder；其 byte layout 属于规范性 [MGS specification](https://panxinmiao.github.io/myth-gaussian-toolchain/zh/specifications/mgs/1.0-fc)，而不是 Engine 架构指南。

MGS 仍是仅支持当前 Schema 的预发布格式。Runtime 会拒绝较早实验资产；Schema 变化时应使用匹配的 Toolchain 重新 cook，而不是依赖 legacy decoder 路径。

SOG v2 source semantics 由 PlayCanvas [格式规范](https://developer.playcanvas.com/user-manual/gaussian-splatting/formats/sog/)定义。MGS 是 Myth 的独立格式，不代表 PlayCanvas 的认可或背书。SplatTransform 的 [MIT 许可证](https://raw.githubusercontent.com/playcanvas/splat-transform/main/LICENSE)不会授予转换后场景内容的使用权；资产许可始终是独立的 Package 与部署职责。

Page 是 CPU 资产与 GPU source residency 之间的传输单位，不是独立透明度层。满足设备限制的小型静态资产可以合并物理驻留单元，以保留低开销快速路径。

## 3. Render World、驻留与逐视图工作集

`PersistentRenderWorld` 只保存 Gaussian 实例的 handle、visibility 和 world transform。资产内容与 GPU buffer 由 renderer-owned `GaussianRenderDomain` 管理，因此场景仍是实例状态的唯一权威，Render World 不需要持有资产副本。

紧凑 source pages 跨帧驻留在 GPU。上传与驱逐受 `RendererSettings::gaussian_residency` 控制；只有成功提交的帧才会发布新的驻留状态。失败或放弃的 render-graph attempt 不会改变持久状态。

同一视图中合成语义兼容的实例共享 `GaussianViewWorkset`。renderer 对工作集进行一次逐点全局排序和一次 indirect draw，从而正确处理来自不同页面或实例、空间上相互穿插的 splats。工作集是相机相关的 RDG transient 资源，不会进入持久 Render World。

主透明路径按世界空间相机距离平方进行从后到前排序，并使用 premultiplied source-over 混合。每个投影 Gaussian 采用 KHR 的局部三西格玛支撑与不重归一化的 `exp(-0.5 * r²)` 核。MGS 将运行时 basis 固定为 identity。没有 filtering Extension 的 MGS 使用严格的 KHR core footprint；required 的 `MYTH_gaussian_filtering` Extension 可以显式加入正值屏幕空间 covariance 方差，并选择只 dilation 或附加 determinant opacity compensation。直接加载的 PLY/SOG/NPZ/SPZ adapter 则保留各自显式的兼容设置。

MGS schema 0.13 引入确定性的根级 `extensionsUsed`、`extensionsRequired` 与 `extensions` 声明。未知 required Extension 会 fail closed；runtime 可以忽略未知 optional object payload，但它仍属于经过认证的 canonical Manifest 内容，schema 级解析/重写工具必须保留。Extension 名称与声明列表采用可移植且按字典序排列的拼写，嵌套 payload object 也按 key 字典序序列化。payload 可通过保留的 `resources` 数组引用普通 Resource，而每个 Resource 仍必须恰好由一个 Page、SharedTable 或 Extension 拥有。

`RendererSettings::gaussian_workset` 设置应用希望使用的逐视图上限；最终容量还会与真实设备限制相交。因此，运行时可加载的资产点数与单帧可 preprocess、排序和绘制的点数是两个不同概念。

`PreserveReferenceDensity` 会在每个 Region 的 desired post-LOD population domain 中分配 workset 配额。当前 active Representation 再通过稳定、嵌套的采样把该 Region 自己的配额映射到各个 Page，因此一次 active 层级的原子切换不会移动其他 Region 的 reference interval 或 source-index selection。预算变化只会扩展或收缩嵌套样本，而不会每帧生成无关样本：受限目标降低的是空间密度，而不是时序身份。Native 与 WASM 可以保留不同的默认容量，同时遵循相同的稳定性契约。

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
`GaussianLodConstraint::Progressive`。如果 desired closure 已完整完成 CPU 解码并在
GPU 驻留，可以直接将其设为 active；否则冷启动会选择预计误差不超过
`progressive_bootstrap_max_error_pixels` 的最粗已制作 Representation，而不是无条件
从最粗层级开始，随后每次原子切换只向 desired 细化一个已存储层级。`Adaptive`
会直接追踪相机最优层级，`CoarsestOnly` 会锁定具有独立 selection 的流。降级可一次
收敛，只有单层的 MGS 自然只进行一次切换。

MGS 的逻辑 selection 已由 view/instance 持有。共享同一 handle 的两个节点可以分别
使用 `Adaptive`、`Progressive` 或 `CoarsestOnly`，两个 camera 也可以持有不同的
active 层级；这种独立性不会复制物理数据，重叠的 Representation closure 仍共享同一
组解码与 GPU-resident Page。Region 短暂离开视锥时会保留 active 与 target lease，
但最多只保留 `visibility_grace_frames`，并会立即停止绘制且不 touch 或刷新 GPU
residency。这个有界宽限期避免相机快速转回后重新冷启动。显式隐藏或删除的实例仍会
立即释放 view 状态，其他长期未使用的 view 状态则受 runtime TTL 限制。

包含 authored error 的 LOD 阈值使用按 view、instance 与 Region 隔离的时间迟滞。
当较粗层级的预计误差仍位于配置死区内时，renderer 会保留上一帧预算前的
camera+hysteresis Representation。全场景预算会另外生成权威 desired 层级，因此预算触发
的降级会立即生效但不会写入历史；其他实例或固定内容的压力移除后，下一次规划即可恢复
时间层级。Instance constraint、selection policy 阈值或 scene splat
budget 变化时会使该历史失效，但不会丢弃 active/target lease。未知 error 的 distance
fallback 仍保持无状态。

## 5. 混合渲染

Gaussian pass 读取不透明几何阶段的深度缓冲，并在 Bloom、Tone Mapping 等后处理之前完成合成。传统网格和 Gaussian 因而共享相同的深度与最终色彩管线。

资产的 `GaussianColorSpace::{SrgbRec709Display, LinRec709Display}` 与 KHR 的颜色空间词汇一致；视图通过 `GaussianCompositingDomain` 独立选择混合语义。默认 `ReferenceEncoded` 使用精确的分段传递函数把所有实例转换到 sRGB/Rec.709 display 域，在一次全局排序中混合，再将完整 Gaussian 层解析为 linear premultiplied HDR。`LinearLight` 则在 preprocess 中逐 splat 转为 scene-linear，供 HDR、雾和原生光照使用。

混合域是逐视图契约，而不是逐资产 workset 分类。因此两种模式都保持一个工作集、一次点级全局排序和一次间接绘制；不会恢复按颜色空间拆分、丢失跨资产顺序的旧路径。`ReferenceEncoded` 的保证限定在 Gaussian 层内，任意 HDR 背景下的严格 display-referred 合成需要更晚的背景感知 resolve。

## 6. Voxel 与 Walk 的独立边界

Walk 碰撞不是另一种 Gaussian Page encoding。当前已实现的路径会完整加载
PlayCanvas/SplatTransform voxel 1.1 companion，将其作为独立的
`VoxelCollisionAsset`，保留压缩 sparse voxel octree，并通过 `CollisionQuery`、
`CharacterCollisionQuery` 和 `WalkControls` 使用。resident legacy 路径继续保留完整
加载与 automatic lattice-spawn convenience 行为；实验性 MCS 提供流式替代路径。

PlayCanvas voxel 数据位于 PlayCanvas render frame。应用应按
`Gaussian node transform * playcanvas_voxel_to_gaussian_render_local_transform()`
的顺序组合变换；这个一次性的绕 Y 轴 180 度 companion adapter 直接进入与渲染共享的
canonical render-local，不依赖资产解码时使用的 source basis。角色碰撞支持任意旋转、
uniform scale 且无 shear 的变换。world-vertical capsule 逆变换成 source-local
oriented capsule 后执行解析查询，无需重新生成碰撞资产，并保持 world-Y 重力。
non-uniform scale 仍不受支持。

实验性的预发布 Myth Collision Stream（MCS）扩展这条独立边界，而不是 Gaussian Page
model。它的 Schema、decoded snapshot query、authenticated range manager、可 clone
的 RAII region demand 与 Package 0.17 bootstrap 已实现。ready demand 会 pin 住完整
空间 Page closure；query 保持同步，并且只对 immutable、完整覆盖的 snapshot 执行。
`Pending` 明确表示 coverage unavailable，绝不表示 empty space；缺失 Page 不得转化成
false-negative collision answer。

MCS 直接制作在 Myth Gaussian render-local 坐标中。Package 0.17 直接应用 authored
`resourceToPackage`，不使用 PlayCanvas Y-rotation adapter；它通过
`packedIndexDigest` 认证 Header + Metadata + Root，核对完整 catalog length，并把 MCS
source digest 绑定到 Package 的 MGS visual root。这个有界 bootstrap 不等于 query
readiness。`AssetServer` 为每个 Package source 调度一个有界 worker，
`MythCollisionWalkSession` 规划 current/swept capsule coverage，并在所需 immutable
snapshot ready 前保持整个 movement frame 不变。MCS spawn 使用有限显式 candidate，
而不是无界 lattice 搜索。当前边界与验收门槛见
[Myth Collision Stream 架构](/zh/architecture/myth-collision-stream)。

这种分离使视觉资产、相机相关 Gaussian 工作集和导航碰撞拥有各自的生命周期，也允许
应用替换控制器或碰撞来源，而不改变 Gaussian 资源模型。

## 7. 临时中心点裁剪

`GaussianInstance::clip` 接受经过校验的 `GaussianClip` 或 `None`。裁剪范围是在
场景节点变换之前、规范 Gaussian render-local 坐标内的闭合 AABB。使用
`Scene::edit_gaussian_instance` 修改，确保 Render World 收到变更；清空后恢复原资产。

预处理着色器在渐显动画之前判断每个解码中心，覆盖所有编码以及随后到达的 LOD 页。
坐标转换使用 source basis 矩阵，不把旋转后的局部框近似为更大的世界 AABB。
保留高斯的协方差尾部仍可能伸出边界，粗 LOD 代表点也可能与原生 Source 中心不同。
主视图与阴影共享此过滤；阴影缓存指纹和视觉取点的时效校验也包含裁剪状态。
裁剪不依赖渐显动画，二者可以独立设置。

此能力只改变渲染/编辑预览，不会重写 MGS、修改 Package 清单、删除标记或裁剪碰撞体。
发布或导出真正修改后的几何内容，仍需要明确的离线 authoring 操作。

## 8. 扩展原则

未来能力应建立在当前稳定边界上：

- 新文件格式可以提供新的页面编码，而不必改变场景 API。
- 离线工具可以打包当前已实现的 PlayCanvas voxel companion。预发布 MCS Schema、
  Page 与 Package 0.17 binding 会扩展独立 collision lifecycle，而不是 Gaussian Runtime selection
  语义；authoring provider 与质量策略属于独立的
  [Myth Gaussian Toolchain](https://panxinmiao.github.io/myth-gaussian-toolchain/zh/)。
- 第二种神经表示应先作为真实实现接入，再判断哪些 residency、相机准备、时域状态和合成接口值得上升为通用抽象。

## 相关文档

- 加载和配置 Gaussian 资产 → [3DGS 融合渲染](/zh/advanced/3dgs-integration)
- 构建和部署 MGS 与 Gaussian Package → [Myth Gaussian](https://panxinmiao.github.io/myth-gaussian-toolchain/zh/)
- 了解原生流式碰撞现状与仍缺少的 Walk 边界 → [Myth Collision Stream 架构](/zh/architecture/myth-collision-stream)
- 了解持久场景与帧合成 → [渲染路径与帧合成](/zh/architecture/rendering-pipeline)
- 了解逐帧资源依赖 → [Render Graph 渲染图](/zh/architecture/render-graph)
