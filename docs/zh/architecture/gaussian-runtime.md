# Gaussian Runtime 架构与路线

Myth 的近期目标是先做出高质量、可测量、可流式扩展的 Gaussian runtime，再由第二种神经表示检验并提炼通用抽象。静态资产迁移、Streamed SOG 生命周期和 source-page 驻留闭环已经落地：格式入口和渲染路径使用编码感知的页面，renderer-owned `GaussianRenderDomain` 管理跨帧 GPU 驻留，流式资产则由独立 sidecar 保存清单、请求和 CPU cache。Myth 不会为了覆盖尚未实现的表示而提前发布笼统的 `Neural*` 公共 API。

## 1. 架构边界

格式语义、内存编码和 GPU 运行时是三个不同的变化轴。当前数据流如下：

```mermaid
flowchart TB
    A["PLY · NPZ · SPZ 适配器"] --> B["MythPackedV1 pages"]
    C["静态 SOG v2 适配器"] --> D["SogV2Native pages"]
    E["显式兼容/参考工具"] --> F["LegacyExpanded page"]
    B --> G["GaussianAsset<br/>语义元数据 + 编码感知页面"]
    D --> G
    F --> G
    G --> R["GaussianRenderDomain<br/>提交事务化 source-page 驻留"]
    L["PersistentRenderWorld<br/>handle · visible · world matrix"] --> R
    R --> H["编码专用 GPU preprocess"]
    H --> I["每视图兼容实例共享 active workset<br/>逐点全局排序与一次 draw"]
    J["Streamed SOG sidecar<br/>lod-meta · tree · chunk lifecycle"] --> K["视锥 · camera LOD · CPU cache<br/>同叶粗层 fallback"]
    K --> R
    V["PlayCanvas voxel 1.1 companion"] --> Q["压缩 SVO<br/>无分配碰撞查询"]
```

### Source-format 与物理编码层

格式适配器负责字节获取、版本和边界验证、解量化以及语义转换，但不再把所有格式强制展开为同一个 128 B/splat CPU 结构。当前所有静态加载器都直接产生 `GaussianAsset`，默认页面大小为 65,536 splats：

- PLY、NPZ 和 SPZ 使用 Myth 自有的 `MythPackedV1`。几何记录保存 f32 position、压缩 quaternion 以及 f16 scale/opacity；SH 使用与实际 degree 匹配的独立表，NPZ 还可让页面共享带索引的 SH 表。
- SOG 使用 `SogV2Native`。CPU 只把 position 解码为 f32，scale、quaternion、SH0 和高阶 SH label 继续保持紧凑字流，codebook 与 SH palette 在页面间共享。

这样，文件格式仍可拥有适合自身的物理布局，而渲染层只依赖页面元数据和受支持的 encoding。SOG 兼容以官方 PlayCanvas / SuperSplat 产物和 conformance fixture 为准；Myth 无需复制 JavaScript 对象模型或把 SOG 定义成全引擎的内部格式。

按编码载荷计算（不含少量页面元数据和 allocator slack），直接索引的 `MythPackedV1` 在 SH degree 0/1/2/3 下分别为 32/48/80/120 B/splat，而旧展开结构固定约 128 B/splat；因此 degree 3 的 PLY/SPZ 当前只是小幅下降，低 degree 资产下降更明显。带共享外观的 NPZ 为约 `28 × N + SH-stride × K` 字节。SOG degree 0/高阶页面分别为 24/28 B/splat，再加一次共享 codebook/palette，因而大型 SOG 通常能获得最大的收益。`GaussianAsset::resident_source_bytes()` 报告并去重这些编码载荷，但不包含输入 archive、图像解码峰值、上传 staging 或每帧 GPU workset，不能把它当作进程总 RAM/VRAM。

### `GaussianAsset` 与显式 legacy 路径

`GaussianAsset` 是当前运行时资产边界：它统一保存点数、包围盒、SH degree、渲染设置和有序页面，同时允许每个页面选择物理编码。CPU 页面是静态驻留请求的默认单位，不是独立的透明度域；满足设备限制的 fully-active indexed `MythPackedV1` 小资产可把多个 CPU 页面合并为一个物理 GPU 上传/驻留单元，以保留低开销快速路径。

原始展开的 `GaussianCloud` 仍保留，用于程序化 legacy 数据、兼容工具和语义回归。它只能通过 `LegacyExpanded` 显式接入；`GaussianAsset::expand_for_reference()` 也只面向 conformance、导出或调试。该转换会重新创建完整的约 128 B/splat CPU 数据，不是加载器或正常渲染路径的一部分。

场景与句柄 API 暂时仍保留 `GaussianCloudHandle`、`gaussian_clouds` 和 `add_gaussian_cloud` 等命名与句柄兼容入口，但其资产存储中的有效载荷已经是 `GaussianAsset`。已有的原始 `GaussianCloud` 数据需显式调用 `GaussianAsset::from_legacy` 转换。

### GPU preprocess 与 active workset

渲染器从持久驻留域请求 source pages，按 `LegacyExpanded`、`MythPackedV1` 或 `SogV2Native` 选择对应的 GPU preprocess。紧凑格式的 quaternion、scale、covariance 和外观数据在 GPU 上展开为当前帧需要的 `Splat2D`。上传预算暂时推迟的页面不会进入本帧 preprocess，会在后续成功提交的帧中继续补齐。

同一视图中具有兼容累积语义的 Gaussian 实例会把本帧可用页面依次 append 到一个 camera-dependent `GaussianViewWorkset`，随后只进行一次深度排序和一次 indirect draw。页面和实例都不再各自排序；相互穿插的实例因此获得逐点深度顺序。该工作集是 RDG transient 资源，不进入 `PersistentRenderWorld`，因为 `Splat2D` 已包含屏幕投影、相机相关 SH 颜色和深度。

工作集拥有整个视图共享的硬上限：当前默认 native 为 400 万、WASM 为 200 万 splats，并进一步受设备 storage-buffer 限制约束。renderer 先以 u64 逻辑前缀汇总所有候选，再把容量精确、确定地分配到各实例和页面，所有 `selected_count` 之和不会超过工作集容量。这样，多实例场景不再让每个实例各自占用一套 400 万点的 projected/sort buffers，transient 显存也不会按大实例数量线性倍增。

当前兼容键首先包含资产的累积色彩空间。相同色彩空间的实例会完整全局排序；混合 linear/sRGB 时会拆成多个 workset，并保留一次性兼容警告。跨这些 workset 的透明度顺序仍是明确的降级路径，长期应统一工作集颜色语义或分离合成域。

这个 **active workset budget 不是文件格式或加载点数上限**。例如，多于 400 万点的 SOG 可以正常解析和流式驻留，但一个 native 视图在一帧中最多 preprocess、排序和绘制预算允许的点数。

### 静态页面驻留闭环与边界

`PersistentRenderWorld` 现在保留轻量 Gaussian instance authority：node handle、`GaussianCloudHandle`、visibility 和 world matrix。Scene 的 tracked transform、visibility 与 handle mutation 会增量刷新该 authority，切换场景时它会随 dormant RenderWorld domain 一起保留；没有 mutation 的静态暖帧不再扫描 `scene.gaussian_clouds`。Scene 仍是唯一权威，RenderWorld 不捕获资产 `Arc` 或版本。

renderer-owned `GaussianRenderDomain` 以 source identity + page id 管理紧凑 GPU source buffers。可见实例的静态页面按页面中心到相机的距离近优先请求；缺页受跨帧 byte budget 和内部 residency-unit count budget 约束。默认 GPU source soft high watermark / 每提交帧上传预算为 native 512 MiB / 64 MiB、WASM 192 MiB / 16 MiB。第一个合法上传单元即使大于 byte budget 也允许前进。共享 SH table、SOG codebook/palette 等物理 buffer 只计费一次。

驻留维护始终用经过时间的 TTL 回收过期单元；另外，超过 high watermark 时，确定性 LRU 会向 75% low watermark 驱逐本次提交未触碰的驻留单元。本次 submitted working set 不会为了满足 soft budget 而被丢弃，因此统计可能暂时报告 `over_budget`。source replacement、page upload、last-used age、eviction 和遥测只在 queue submission 成功后一起发布；放弃的 graph attempt、失败的 surface acquisition 或未提交的 prepare 不会改变持久状态。RDG 仍只表达当前帧的依赖、pass、attempt owner 和 transient workset。

`RendererSettings::gaussian_residency` 暴露 GPU source budget 与逐帧上传 budget，`Renderer::gaussian_residency_stats()` 报告最近一次成功提交的 resident/requested/miss/uploaded/deferred/evicted residency units 与 source bytes。一个单元通常对应一个 CPU 页面；fully-active indexed `MythPackedV1` 快速路径会把多个 CPU 页面合并成一个单元。resident/evicted bytes 是物理 buffer 去重后的精确值，request/miss/upload/deferred bytes 是预算计费估算。这些数据不包括 allocator slack、输入 archive、图像解码峰值或 transient active workset。

对**静态资产**而言，这个闭环仍不是空间 LOD 或网络流式系统：当前只有 instance visibility gate 和页面中心近优先，可见静态资产的全部页面最终仍会被请求，CPU 也完整持有静态 `GaussianAsset`。Streamed SOG 在此驻留域之上增加了独立的 out-of-core 生命周期，而没有改变静态格式的行为。

## 2. 当前切片：静态 SOG v2

静态 SOG v2 路径提供严格、可测试的 PlayCanvas / SuperSplat 兼容入口：

- 支持打包 `.sog` 和未打包 `meta.json` + WebP/PNG streams；
- 校验版本、数量、尺寸、文件引用、codebook 和 SH 索引；
- 解码 means，并保留 rotation、scale、opacity 与 SH 的紧凑 SOG 表示；
- 直接创建分页 `SogV2Native` 资产，由 GPU preprocess 完成 covariance 与外观展开；
- 使用官方工具生成的 fixture 做回归验证，并同时覆盖 native 与 WASM 构建。

旧的 native 100 万 / WASM 50 万 splat 兼容上限已经移除；SOG v2 格式本身也没有这个上限。静态加载器仍保留 archive 大小、单流/总流大小、图像尺寸和解码图像总字节数等安全资源预算，因此“没有格式特有的点数上限”不代表接受无限输入。

这一阶段证明的是**格式语义、紧凑资产入口、编码感知渲染兼容和静态 GPU source-page 驻留**，不是完整的 out-of-core runtime。当前只接受自包含 `.sog`，或由安全相对路径组成的未打包 streams；不跟随 bundle 缺失项指向的外部 URL，也不允许 metadata 注入绝对 URL。数据图必须是保留原始 8-bit 通道的 lossless WebP 或 PNG。

## 3. Streamed SOG 的独立生命周期

官方 Streamed SOG 不能降级成“递归下载全部文件后创建一个静态 `GaussianAsset`”。`load_gaussian_sog(".../lod-meta.json")` 现在建立一个 metadata-only 顶层资产和独立 sidecar：

1. 严格解析正式 v1 `lod-meta.json`，同时兼容缺少 `version`/`count`/`counts` 的 SuperSplat 预发布清单；校验树、包围盒、稀疏 LOD、chunk 内连续 splat-index 范围和安全相对路径。
2. 首次完成只请求可选 environment 与每个叶节点最粗表示涉及的 chunk。顶层 handle 在这一 bootstrap 完整解码后进入 loaded；更细数据由相机驱动继续到达。
3. 每个 `filenames[]` 项是一个标准未打包 SOG v2 子资源。`offset` 是该 chunk 解码后的 **splat 索引**，不是 HTTP 字节偏移；本实现和官方管线一样获取完整 chunk，不伪造 byte-range 请求。
4. 一个 chunk 只解码为一个紧凑 `SogV2Native` 物理资产和约 65K splat 的物理页面；该 chunk 内所有叶/LOD range 只是 `(page, source_start, count)` 区间视图，共享 point stream 与 codebook/palette，不创建每叶副本。
5. 全局请求器最多同时运行两个 chunk job；顶层 URI/handle 会去重，每个清单为每个唯一 chunk 维护一份状态，并提供优先级、两次重试、逻辑取消、迟到结果代际淘汰和 100 update 冷却。不同清单间尚不合并相同的 chunk URL。HTTP transport 在响应头到达前未必能物理中止，因此正确性依赖取消标记加代际校验，而不是假定 abort 必然即时生效。`GaussianStreamStats` 还累计当前 generation 已接受的完整 fetch/decode 次数、编码字节、紧凑解码字节、wall time 与失败；已取消或迟到的结果不会污染这些值，并单独统计逻辑取消次数。
6. 解码后的 CPU chunk 进入全局 LRU（native 512 MiB、WASM 128 MiB）。bootstrap chunk 被固定；无需求数据经过冷却且超预算后才可淘汰。删除或替换顶层 handle 会取消并清理相应 sidecar。

`GaussianStreamSnapshot::stats()` 除当前请求/缓存状态外，还累计报告实际完成的 chunk fetch/decode 次数、编码输入字节、解码后驻留字节、fetch/decode wall time，以及 fetch 失败、decode 失败和逻辑取消数。bootstrap 与相机需求加载走同一统计路径；工作结果只有在 source generation 和 request generation 都验证通过后才会发布，因此取消后的迟到完成或已被替换的请求不会污染累计值。

渲染器在 source-local 空间用叶 AABB 到相机的最近距离选择几何 LOD，并应用 FOV 修正、可选 behind-camera penalty、视锥裁剪和包含静态 Gaussian 的 scene-wide splat budget。LOD 0 是最细层；清单可以缺层。超预算时从远到近逐级降质，有余量时仅在完整更细层能容纳时从近到远升级。重型叶遍历最多复用 10 帧，但会定期强制刷新，避免原地旋转后可见性永久陈旧。

内部节点不包含可绘制数据，所以回退不是“画父节点”。每个叶节点保留自己的 active range：新 range 只有在其所有 GPU source pages 完整提交后才原子切换；加载期间继续画同叶的旧 LOD。若 active CPU chunk 被淘汰，则优先使用同叶已就绪的更粗 range。renderer 还预取一个实际存在的更细层级。environment 始终请求和绘制，并与官方行为一样不参与逻辑 LOD budget。

静态 SOG 与 Streamed SOG 共享量化、codebook、SH、页面编码和 GPU preprocess，但拥有不同的资产身份与 CPU 生命周期。`GaussianAsset` 因此仍是静态资产边界；流式顶层只保存语义元数据，物理 chunk 页面由 sidecar snapshot 按帧交给渲染器。

### Walk voxel 边界

Walk 碰撞不是 `GaussianAsset` 的另一种页面 encoding。`3dgs-voxel` 把 PlayCanvas/SplatTransform 1.1 JSON/BIN 伴随资产保留为独立的压缩 `VoxelCollisionAsset`，由自己的 handle/storage 管理，并把官方 `.voxel.zip` 作为严格配对的分发容器直接兼容。Native 本地 source-loader 把 JSON/BIN 或 ZIP entry 的 bounded chunks 直接填入最终 node/leaf word arrays，避免 encoded binary 与 word tree 的完整双驻留；查询布局仍是两个紧凑 `Box<[u32]>`。通用 `CollisionQuery` 继续提供 occupancy、near-first raycast 与 penetration；面向角色运动的 `CharacterCollisionQuery` 额外提供无歧义 capsule overlap 和带 TOI/法线的连续 capsule cast，Point-and-Go 则使用只命中真实体素数据的 occupied-only ray。所有路径都直接遍历压缩 SVO，不展开 dense grid。这样 Gaussian source residency、camera-dependent workset 与导航碰撞的生命周期互不污染。

格式 1.1 的 bounds 位于 PlayCanvas render frame；Myth 用唯一的 `playcanvas_voxel_to_gaussian_render_local_transform()` 再接 Gaussian node-to-world。运行时不隐式猜测 entity transform，也拒绝会破坏 sphere/capsule 语义的 non-uniform scale、shear 或倾斜竖直轴。

`myth_app::WalkControls` 在 world-space query 上运行参数化角色 profile：60 Hz 固定物理步、每显示帧最多 10 个追赶步、bounded multi-contact recovery、CCD sweep-and-slide、事务式 up/forward/down step、ground snap、重力和跳跃。每个 fixed tick 只有在最终 capsule clean 时才提交；局部恢复失败回滚为 blocked，入口状态真正不可解才返回错误。状态明确区分 `Grounded / Airborne / Stuck`。voxel 专用 spawn policy 在有限 lattice 邻域中检查完整脚印支撑、净高、bounds 和最终 capsule，以显式 sample budget 防止同步病理遍历；失败不改变 controller 或旧 spawn，成功 pose 可事务式 reset。通用 `Camera::screen_ray` 和 input-only `WalkTargetNavigator` 负责把点击目标转换为相同的 `WalkCommand`，不复制碰撞物理。窗口层把 pointer lock、relative mouse 与失焦清键作为独立能力，controller 本身不依赖文件格式、资产 handle 或窗口后端。

## 4. 依赖关系与并行化

- **GPU-driven / Render World：** 静态页面驻留已建立在稳定的 `PersistentRenderWorld` instance authority 上，并通过成功提交事务维护 GPU 生命周期。正式 Streamed SOG 可复用这条边界，不必等待 Rayon 或把 Gaussian 塞进通用 GPU Scene 表。
- **Rayon：** 不是格式迁移的前置条件。先用 conformance 测试锁定语义，再对已测量的字节解析、图像解码和量化转换热点并行化。covariance 等紧凑数据展开已移到 GPU；native 可对剩余 CPU 热点使用 Rayon，WASM 则需要单独评估 worker、线程与 SIMD 路径。
- **通用神经渲染抽象：** 暂不发布。等第二种表示真正接入后，再从资源驻留、相机依赖准备、时域状态和合成需求中提炼交集。

## 5. 实施顺序

1. **静态资产迁移（已完成）：** PLY、NPZ、SPZ、SOG 直接生成分页 `GaussianAsset`，渲染器按 encoding GPU 解码，并建立统一的实例 workset。
2. **静态驻留闭环（已完成）：** 建立 RenderWorld instance authority、提交事务化 GPU source-page 驻留、上传预算、物理字节去重计费、TTL/LRU eviction 与运行时遥测。
3. **Streamed SOG 基础运行时（已完成）：** 加入 `lod-meta.json`/tree/range 语义、受限请求生命周期、chunk-shared CPU cache、相机 LOD、同叶粗层回退和预算化 GPU 提交。
4. **流式性能闭环（进行中）：** 已加入无窗口、有限阶段、自然退出的真实资产 camera trace，按 accepted generation 统计 fetch/decode 字节与时间，并完成跨实例 per-view 全局 workset。仍需完成 HTTP 冷/暖缓存矩阵、WASM 浏览器 trace、Hotel 级超大场景、workset 容量向 LOD 的自适应反馈与移动端门禁，再依据数据决定 Rayon、Web Worker/SIMD 和更深的 GPU decode/sort 优化。
5. **Walk（Native + 真实资产切片已完成）：** 已接入官方 voxel 1.1 JSON/BIN 与 `.voxel.zip`、无双驻留的 Native bounded source decode、坐标 adapter、无分配 SVO、连续 capsule cast、事务式多接触 controller、近邻 spawn/reset、平台中立 relative-input/capture、通用 screen ray、occupied-only picking，以及 Point-and-Go/Direct 双模式。`gaussian_splatting_viewer` 负责可选 sidecar 的人工加载、出生点选择与完整交互；`gaussian_splatting` 仅保留渲染/性能基准及无窗口真实资产门禁。Castello di Buttrio 的 811 万 splat + 5 cm voxel 伴随资产由该门禁执行 1,800 fixed ticks 并逐步验证 clean capsule；每个路径阶段终点及持续停滞接触点还必须保留反向和至少一个斜向逃逸路径，可达目标则必须以 `Arrived` 完成。同协议 GPU trace 仍与 `88960c82` 比较。Web 仍明确拒绝未经 `pointerlockchange/error` 确认的伪 capture；下一切片是浏览器 sidecar URL、pointer-lock 生命周期、tap/mobile input、Gaussian/scene picker 和接近 24-bit 极限的浏览器内存门禁。
6. **第二种表示：** 用真实实现检验共享边界，再决定 Myth 的神经渲染基础设施和公共 API。

## 相关文档

- 使用静态 Gaussian 资产 → [3DGS 融合渲染](/zh/advanced/3dgs-integration)
- 了解持久场景与帧合成 → [渲染路径与帧合成](/zh/architecture/rendering-pipeline)
- 了解逐帧资源依赖 → [Render Graph 渲染图](/zh/architecture/render-graph)
