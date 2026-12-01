# Myth Collision Stream 架构

Myth Collision Stream（MCS）按空间区域加载导航碰撞数据，独立于 Gaussian
渲染分页。MCS 0.1 和 Gaussian Package 0.17 的配套绑定为实验功能，请使用匹配的
Toolchain 烘焙碰撞数据。

## 支持的来源

| 来源 | 加载与查询 |
| --- | --- |
| PlayCanvas voxel 1.1 JSON/BIN 或 ZIP | 完整读取为常驻的 `VoxelCollisionAsset`，保留 PlayCanvas 体素局部坐标。 |
| Packed MCS 0.1 | 验证索引后按需读取和解码页面。查询快照支持点、射线、球体和胶囊体查询。 |
| Gaussian Package | 0.17 可绑定明确标记类型的 Packed MCS 配套资源。0.15 可读取旧版 PlayCanvas 配套资源。 |

将独立的 PlayCanvas 体素资源挂到高斯节点时，使用
`node_to_world * playcanvas_voxel_to_gaussian_render_local_transform()` 构建碰撞查询。
该函数绕 Y 轴旋转 180°，将体素对齐到高斯渲染局部坐标系。通过 Gaussian Package
加载 PlayCanvas 配套资源时，碰撞绑定的 `resource_to_package()` 已包含这次旋转，
再与 Package 的世界变换组合即可。

通过 HTTP 部署 Packed 资源时，服务器需支持字节范围请求。Package 初始化会验证
来源和索引。应用按查询区域请求覆盖，并决定如何处理传输失败和覆盖暂不可用的情况。

## Ownership 与执行模型

MCS 将异步 transport 与同步碰撞权威分开：

```mermaid
flowchart LR
    A["MCS resource<br/>header · index · pages"] --> B["Package-owned MythCollisionRangeManager<br/>async I/O · validation · decode · cache"]
    B --> C["RAII region demand<br/>Page closure + pins"]
    C --> D["immutable query snapshot<br/>完整覆盖区域"]
    D --> E["CharacterCollisionQuery<br/>同步 overlap + cast"]
    E --> F["WalkControls<br/>coverage plan · hold/rollback"]
    C -. "最后一个 lease 释放" .-> G["unpinned LRU candidates"]
    G --> B
```

range manager 持有 source generation、经过认证的 index 状态、single-attempt 异步读取、
decoded Page 共享、cache budget 与 eviction。`AssetServer` 为每个 Package source 最多
启动一个排队 worker；已释放 demand 会被解除链接，不会遗留历史 future。
`WalkControls` 和碰撞 query method 不执行 I/O，不等待 future，也不推进 transport 状态。

region demand 是 immutable、可 clone 的 RAII lease。它表示某个 local-space 查询
区域所需的完整物理 Page closure。相互重叠的 demand 共享 decoded Page 与物理 pin。
最后一个 lease 释放后，其 Page 才具备 eviction 资格；释放不要求立刻清空 cache。
它们只会参与 manager 有界 LRU admission eviction；处于 pin 状态的 Page 不是
admission-eviction candidate。

Package binding 通过 clone-shared `GaussianPackageAssetLease` 持有一个 manager。释放
最后一个 Package clone 会显式退役 source generation，即使调用者仍保留 manager、demand
或 snapshot clone。直接 manager owner 可以调用 `retire()`；最后一个 manager Drop 也会
退役。Runtime 会在 transport 允许时取消 pending read，以 generation 拒绝迟到结果，
并令保留的 token/snapshot stale。目前尚无全局 AssetServer collision-handle registry 或
replacement API。

## Readiness 是碰撞正确性的一部分

MCS 会区分 asset bootstrap 与 query readiness。经过认证的有界 header/index 发布后，
应用可以创建空间 demand，但这不表示所有碰撞查询已经 ready。

demand 对外暴露四种不同状态：

- `Pending`：至少一个必需 Page 尚未完成解码和 pin。
- `Ready`：完整 immutable Page closure 已生成可同步查询的
  `MythCollisionRangeSnapshot`。
- `Failed`：transport、integrity、decode、source generation 或 policy validation 失败。
- `Stale`：owning source generation 已被 invalidate 或 retire。

查询未知或已释放 token 时会得到独立的 `Missing` observation，而不是虚构 demand state。

`Pending` 绝不表示空空间。缺失、过期或失败的 Page 不得像“其中没有几何”一样返回
`false`、`None` 或更短的 cast。调用者必须在创建 query snapshot 前得到明确的
unavailable/not-ready 结果，或在 readiness 失效时得到明确 query error。Walk 可以
保留此前已覆盖的安全状态、暂停受约束运动，或切换到应用明确选择的 fallback；但不能
穿过未知空间。

query snapshot 覆盖 authenticated local-space tile bounds，并独立保留 decoded closure、
publication-budget receipt 与 source-generation guard；它不保留 demand 对象。demand lease
存活期间会 pin cache entry。只有完整 shape 或 swept-shape bounds 位于 snapshot coverage
内时，才能执行 capsule overlap 与 cast。Page 边界不能制造碰撞空洞或改变 contact 结果。

## 预发布格式与坐标契约

MCS wire contract 属于 target-independent schema code，而不是 renderer 或
AssetServer。它已实现在 `crates/myth_gaussian/src/collision/`，使 Toolchain 与 Runtime
共享 canonical validation 和 content-identity 规则。

预发布格式提供：

- collision-local bounds、voxel 或 cell resolution 与 Page-grid metadata；
- 把 query region 映射到确定性 Page ID 的有界空间索引；
- 具有明确 decoded-size 上限、可独立解码的 Page payload；
- 经过认证的 header/index 与每个 Page payload 的 digest；
- 面向 range transport 的 checked offset、length、count 与 non-overlap 规则；
- 足以支持跨 Page 精确 point、ray、sphere 与 vertical-capsule query 的 closure 或 halo。

byte layout 仍是预发布且只支持 current Schema；不兼容的实验资产必须用匹配的
Toolchain 重新 cook。

Package 0.17 通过独立的 `packedIndexDigest` 认证 Packed MCS companion。该摘要只覆盖
Header + Metadata + Root，因此 Runtime 无需 hash 或下载完整文件就能发布有界
bootstrap。catalog `byteLength` 必须与完整 transport 长度相等；Directory Shard 与 Page
再通过 Root 获得认证。发布前，authenticated MCS metadata 中的 MGS source index digest
必须等于 Package visual 的 trusted MGS root。`resources[].sha256` 仍表示完整 resource
的 catalog identity，不能取代有界 index trust anchor。

MCS 数据直接制作在 Myth Gaussian render-local 坐标中。Package companion 的
`resourceToPackage` 从该坐标系开始。MCS 不会推断或组合 PlayCanvas 绕 Y 轴 180 度的
canonicalization。scene/node transform 会像其他 package-local resource 一样，在
companion transform 之后应用。

角色查询支持任意资源旋转和有限、非零的均匀缩放。世界重力沿负 Y，竖直角色胶囊体
经逆变换得到资源局部空间中的定向胶囊体，用于解析重叠和连续扫掠查询。经过验证的
页面覆盖必须包含胶囊体的完整闭合边界。缺少覆盖时会暂停本次移动。

## 接入 Walk

`MythCollisionWalkSession` 为角色当前胶囊体和本次移动扫掠的区域计算覆盖范围，
在后台请求页面，并在预取下一区域时继续使用当前可用的碰撞快照。必要覆盖暂不可用时，
控制器保持在上一次安全状态。应用可以决定如何提示终止性错误或切换到备用模式。

流式场景的出生需要提供有限组世界空间视点。Viewer 可将 Gaussian 绘制拾取结果作为
候选。碰撞快照会在完整覆盖范围内校验候选位置。常驻 PlayCanvas 资源仍可使用
`spawn_near_voxel`。

## 相关文档

- Gaussian 渲染 ownership 与独立碰撞边界 →
  [Gaussian Runtime 架构](/zh/architecture/gaussian-runtime)
- Viewer 碰撞加载与 Walk 用法 →
  [3DGS Viewer 导航](/zh/advanced/3dgs-viewer-navigation)
- MGS 视觉流式生命周期 →
  [3DGS 流式加载](/zh/advanced/3dgs-streaming)
