# Myth Collision Stream 架构

> 状态：实验性预发布实现。MCS 0.1 wire/query core、Toolchain writer、经过认证的
> file/HTTP range manager、Gaussian Package 0.17 binding 与 coverage-driven Walk
> 路径均已实现。格式尚不是稳定 release contract；应用仍需明确选择 cache、retry
> 与 fallback policy。

Myth Collision Stream 用于空间流式导航碰撞，同时不把碰撞数据耦合到 Gaussian
渲染 Page。本记录描述当前预发布实现与仍缺少的应用边界。它不是规范性 byte-format
说明；Package bootstrap 本身也不表示任意 query 或 Walk 已经 ready。

## 1. 当前边界与目标边界

| 领域 | 当前已实现 | 标记 Walk 支持前仍需完成 |
| --- | --- | --- |
| 物理格式 | PlayCanvas voxel 1.1，以及由 Toolchain 制作的预发布 authenticated MCS 0.1 packed Page | 稳定 release/version policy |
| CPU 驻留 | Resident PlayCanvas SVO，或 authenticated MCS index 加每 source 有界 decoded Page cache | 应用级 memory-pressure policy 与聚合 diagnostics |
| 查询 | Resident query，以及完整 pinned `MythCollisionSnapshot` 的 point、ray、sphere 与 capsule query | Walk contract 之外应用 query 的专用 planner |
| I/O | Legacy 完整加载；有界 file/HTTP MCS Range read；每个 Package source 一个排队 worker | 可选 retry 与跨 source 调度 policy |
| Package | Toolchain 输出的 Package 0.17 typed MCS companion；严格读取 legacy 0.15 PlayCanvas Package | 不支持 Range 的服务器部署 policy |
| 坐标 | Legacy PlayCanvas Y adapter；MCS 直接保留 authored transform；Walk 共用经过验证的 transform | tilted gravity 或非 uniform capsule transform（若产品需要） |
| Walk | coverage planning、后台 demand resolve、整帧 rollback/hold、显式 streamed spawn 与 Viewer 集成 | straight-line Point-and-Go 之外的产品导航 policy |

当前 `VoxelCollisionAsset` 路径仍是有效的 resident backend。MCS 不会重新定义
PlayCanvas voxel 1.1；首个 MCS 实现也不得静默改变现有 companion transform 或
查询结果。

## 2. Ownership 与执行模型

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

## 3. Readiness 是碰撞正确性的一部分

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

## 4. 预发布格式与坐标契约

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

角色查询支持任意资源旋转，以及有限、非零的 uniform scale，仍不接受 shear。
世界重力保持沿负 Y：world-vertical 角色 capsule 通过逆变换成为 source-local 的
oriented capsule，使用解析 overlap 和连续 sweep 查询。完整的闭合 capsule bounds
参与认证 Page coverage，缺页仍会暂停整个移动事务。non-uniform scale 和 tilted
gravity 仍属于独立的 query-model 变更，不是 MCS transport 能力。

## 5. Engine 边界

最小实现会继续分离 Schema、decoded query data 与 transport ownership：

| Crate/path | 职责 | 状态 |
| --- | --- | --- |
| `crates/myth_resources/src/voxel_collision.rs` | Resident PlayCanvas voxel asset 与 query | 已实现；保留为 legacy backend |
| `crates/myth_gaussian/src/collision/` | MCS Schema、packed layout、limit、integrity 与 canonical validation | 已实现，预发布 |
| `crates/myth_resources/src/myth_collision.rs` | decoded Page 表示与 immutable synchronous query snapshot | 已实现，预发布 |
| `crates/myth_assets/src/collision_stream.rs` | 异步读取、排队 demand 合并、pin、source generation、cache admission 与 retirement | 单 source 已实现；设计上没有 global registry |
| `crates/myth_assets/src/server.rs` | range config、Package-owned source bootstrap 与每 source 后台 worker 启动 | 已实现，预发布 |
| `crates/myth_gaussian/src/package.rs` | Package 0.17 typed MCS companion 与严格 legacy 0.15 reader | 已实现，预发布 |
| `crates/myth_assets/src/package.rs` | bootstrap transaction、source binding、clone-shared retirement lease 与直接 MCS transform | 已实现，预发布 |
| `crates/myth_app/src/walk_controls.rs` | 格式无关运动、有界 recovery、streamed rollback 与显式 spawn-query 边界 | 已实现 |
| `crates/myth_app/src/walk_streaming.rs` | Package MCS coverage planning、active/pending working set 与同步 Walk transaction | 已实现，预发布 |

collision manager 应复用现有 `AssetReader` 的 range/cancellation 能力，以及 MGS 已验证的
source-generation/RAII lifecycle 模式，但仍保持独立 manager 与 cache：collision 是具有
fail-closed coverage 语义的 CPU query authority，不是 renderer-owned Gaussian
Representation。

## 6. Package 与 Walk 迁移

迁移会分阶段进行，使 legacy deployment 全程保持可用：

1. **Resident baseline（已实现）。** 继续接受 PlayCanvas voxel 1.1 JSON/BIN 与 ZIP，
   保留既有 Y-rotation adapter 和完整加载后再发布的行为。
2. **MCS core（已实现，预发布）。** 已有共享 Schema validation、decoded Page query、
   独立 range manager、RAII region demand、immutable snapshot，以及明确的
   Pending/Ready/Failed/Stale 状态。
3. **Package binding（已实现，预发布）。** Package 0.17 在不下载全部 Page 的前提下
   认证并发布 MCS index/bootstrap，把它绑定到准确的 MGS visual source，并通过 clone
   共享 terminal retirement。Package 0.15 只保留 legacy PlayCanvas companion 读取；
   authored MCS `resourceToPackage` 直接使用，不经过 PlayCanvas adapter。
4. **Walk integration（已实现，预发布）。** `MythCollisionWalkSession` 会规划 current
   与 swept capsule coverage，排队后台 demand，在预取下一区域时保留已覆盖的 active
   snapshot；必要 coverage 未 ready 时会保持整个 controller frame 不变。streamed spawn
   消费一组有限且显式的 world-space eye candidate。
5. **Viewer 集成（已实现，预发布）。** Viewer 只把 Gaussian rendered pick 当作显式
   candidate；spawn 与运动的权威仍是 authenticated MCS collision。界面会提供
   pending/failure feedback 并显式 fallback，切换或移除 collision 时释放 session lease。
   详细 cache statistics 目前由 session API 提供，尚未显示在 Viewer UI 中。

resident PlayCanvas 路径继续保留 `spawn_near_voxel` convenience API。MCS 路径刻意不推断
全 lattice 搜索：应用或 Viewer 提供有界 candidate，再由同一个格式无关 movement core
在完整 authenticated coverage 上验证。

## 7. 验收门槛

在完成以下边界验证前，MCS 不能标记为 supported：

- canonical header/index/Page validation 能拒绝 overflow、range overlap、超限 decode
  声明、未知版本与 digest mismatch；
- canonical Toolchain fixture 包含两个独立认证的 Page；resident/dense expectation 与 MCS
  在 point、ray、sphere、capsule overlap 与 capsule cast 上一致，包括 Page 边界；
- missing Page、stale generation 与已释放 demand 永远不会报告 clean space；
- 并发且重叠的 demand 共享 read 与 pin；配置 CPU budget 或 memory pressure 只回收
  unpinned Page；
- file 与真实 HTTP range transport 只加载有界 bootstrap，不会在首次 region query 前
  获取完整 companion；
- Package rollback、clone/drop ownership、collision replacement 与失败 bootstrap 不会
  发布或保留 stale resource；
- coverage pending 时 Walk byte-for-byte 保持整帧不变，terminal stream failure 会显式
  fallback。closed Page-boundary query 在两侧 Page 都 pinned 前保持 unavailable；完整
  closure ready 后，authenticated cast 与 Walk contact 不会 tunnelling；
- legacy PlayCanvas file、transform、Package companion 与 Walk test 保持既有结果。

## 相关文档

- Gaussian 渲染 ownership 与独立碰撞边界 →
  [Gaussian Runtime 架构](/zh/architecture/gaussian-runtime)
- 当前 resident collision 与 Walk 用法 →
  [3DGS Viewer 导航](/zh/advanced/3dgs-viewer-navigation)
- MGS 视觉流式生命周期 →
  [3DGS 流式加载](/zh/advanced/3dgs-streaming)
