# Myth Collision Stream 架构

> 状态：规划中的预发布架构。Myth Collision Stream（MCS）目前还不是
> Engine 或 Package 已支持的格式；已实现的碰撞路径仍是完整驻留的
> PlayCanvas/SplatTransform voxel 1.1 companion。

Myth Collision Stream 是空间流式导航碰撞的工作设计，它不会把碰撞数据耦合到
Gaussian 渲染 Page。本记录在 wire format 与公共 API 实现前固定预期的 ownership
与安全边界。它不是格式规范，也不表示当前 Runtime 已能部署 `.mcs` 资产。

## 1. 当前边界与目标边界

| 领域 | 当前实现 | MCS 目标 |
| --- | --- | --- |
| 物理格式 | PlayCanvas voxel 1.1 JSON/BIN 或 ZIP | 经过认证、可独立解码的空间 Page |
| CPU 驻留 | 发布前完整持有压缩 sparse voxel octree | 常驻有界 index，按需缓存已解码碰撞 Page |
| 查询 | 对 `VoxelCollisionAsset` 进行同步查询 | 对 immutable、完整且已 pin 的 Page snapshot 进行同步查询 |
| I/O | 一次性完整加载 companion | 由 collision stream manager 持有的异步 range/resource read |
| Package | Package 0.15 只接受两种 PlayCanvas companion format | 未来 Package Schema 声明 typed MCS companion 及 integrity metadata |
| 坐标 | PlayCanvas render frame，加一次绕 Y 轴 180 度的 adapter | Myth Gaussian render-local，不使用 PlayCanvas adapter |
| Walk | 角色运动已泛化，自动 voxel spawn search 仍绑定 PlayCanvas | Region demand 加格式无关 query 与 spawn 边界 |

当前 `VoxelCollisionAsset` 路径仍是有效的 resident backend。MCS 不会重新定义
PlayCanvas voxel 1.1；首个 MCS 实现也不得静默改变现有 companion transform 或
查询结果。

## 2. Ownership 与执行模型

MCS 将异步 transport 与同步碰撞权威分开：

```mermaid
flowchart LR
    A["MCS resource<br/>header · index · pages"] --> B["AssetServer collision stream manager<br/>async I/O · validation · decode · cache"]
    B --> C["RAII region demand<br/>Page closure + pins"]
    C --> D["immutable query snapshot<br/>完整覆盖区域"]
    D --> E["CharacterCollisionQuery<br/>同步 overlap + cast"]
    E --> F["WalkControls"]
    C -. "最后一个 lease 释放" .-> G["unpinned LRU candidates"]
    G --> B
```

collision stream manager 持有 source generation、经过认证的 index 状态、异步读取、
retry、decoded Page 共享、cache budget 与 eviction。`WalkControls` 和碰撞 query
method 不执行 I/O，不等待 future，也不推进 transport 状态。

region demand 是 immutable、可 clone 的 RAII lease。它表示某个 local-space 查询
区域所需的完整物理 Page closure。相互重叠的 demand 共享 decoded Page 与物理 pin。
最后一个 lease 释放后，其 Page 才具备 eviction 资格；释放不要求立刻清空 cache。
处于 pin 状态的 Page 不是 memory-pressure eviction candidate。

删除或替换 collision handle 会退役其 source generation。Runtime 会在 transport
允许时取消 pending read，以 generation 拒绝迟到结果；旧 demand token 也不能在
同一 public handle 被复用后误认为新 source 有效。

## 3. Readiness 是碰撞正确性的一部分

MCS 会区分 asset bootstrap 与 query readiness。经过认证的有界 header/index 发布后，
应用可以创建空间 demand，但这不表示所有碰撞查询已经 ready。

demand 在概念上有三种状态：

- `Pending`：至少一个必需 Page 尚未完成解码和 pin。
- `CpuReady`：整个 immutable Page closure 已可用于同步查询。
- `Failed`：transport、integrity、decode、source generation 或 policy validation 失败。

`Pending` 绝不表示空空间。缺失、过期或失败的 Page 不得像“其中没有几何”一样返回
`false`、`None` 或更短的 cast。调用者必须在创建 query snapshot 前得到明确的
unavailable/not-ready 结果，或在 readiness 失效时得到明确 query error。Walk 可以
保留此前已覆盖的安全状态、暂停受约束运动，或切换到应用明确选择的 fallback；但不能
穿过未知空间。

query snapshot 覆盖一个声明的 local-space 区域，并保留用于 pin 住 closure 的 demand。
只有完整 shape 或 swept-shape bounds（包括格式规定的边界 halo）位于该 coverage 内时，
才能执行 capsule overlap 与 cast。Page 边界不能制造碰撞空洞或改变 contact 结果。

## 4. 规划中的格式与坐标契约

目标 MCS wire contract 属于 target-independent schema code，而不是 renderer 或
AssetServer。规划中的 Engine 边界是 `crates/myth_gaussian/src/collision/`，使 Toolchain
与 Runtime 共享 canonical validation 和 content-identity 规则。

预发布格式预计提供：

- collision-local bounds、voxel 或 cell resolution 与 Page-grid metadata；
- 把 query region 映射到确定性 Page ID 的有界空间索引；
- 具有明确 decoded-size 上限、可独立解码的 Page payload；
- 经过认证的 header/index 与每个 Page payload 的 digest；
- 面向 range transport 的 checked offset、length、count 与 non-overlap 规则；
- 足以支持跨 Page 精确 point、ray、sphere 与 vertical-capsule query 的 closure 或 halo。

以上是架构要求，不是已冻结的 byte layout。MCS 在预发布期间只支持 current Schema；
不兼容的实验资产必须用匹配的 Toolchain 重新 cook。

MCS 数据直接制作在 Myth Gaussian render-local 坐标中。Package companion 的
`resourceToPackage` 从该坐标系开始。MCS 不会推断或组合 PlayCanvas 绕 Y 轴 180 度的
canonicalization。scene/node transform 会像其他 package-local resource 一样，在
companion transform 之后应用。

首个 Runtime 可以继续采用当前角色查询的 transform 限制：finite non-zero uniform
scale、无 shear，且 local Y 与 world Y 平行。tilted gravity 或 non-uniform transform
下的 capsule 支持属于另一项 query-model 变更，不是 MCS transport 能力。

## 5. 规划中的 Engine 边界

最小实现会继续分离 Schema、decoded query data 与 transport ownership：

| Crate/path | 职责 | 状态 |
| --- | --- | --- |
| `crates/myth_resources/src/voxel_collision.rs` | Resident PlayCanvas voxel asset 与 query | 已实现；保留为 legacy backend |
| `crates/myth_gaussian/src/collision/` | MCS Schema、packed layout、limit、integrity 与 canonical validation | 规划中 |
| `crates/myth_resources/src/myth_collision.rs` | decoded Page 表示与 immutable synchronous query snapshot | 规划中 |
| `crates/myth_assets/src/collision_stream.rs` | source registry、异步读取、demand 合并、pin、cache policy、retry 与 prune | 规划中 |
| `crates/myth_assets/src/server.rs` | 公共 load、demand、snapshot、policy 与 memory-pressure 入口 | 规划扩展 |
| `crates/myth_gaussian/src/package.rs` | 未来 Package Schema 中的 typed MCS companion | 规划扩展 |
| `crates/myth_assets/src/package.rs` | bootstrap transaction、binding lease 与格式特定 transform | 规划扩展 |
| `crates/myth_app/src/walk_controls.rs` | 格式无关运动与 spawn-query 边界 | 部分已实现；仍需迁移 |

collision manager 应复用现有 `AssetReader` 的 range/cancellation 能力，以及 MGS 已验证的
source-generation/RAII lifecycle 模式，但仍保持独立 manager 与 cache：collision 是具有
fail-closed coverage 语义的 CPU query authority，不是 renderer-owned Gaussian
Representation。

## 6. Package 与 Walk 迁移

迁移会分阶段进行，使 legacy deployment 全程保持可用：

1. **Resident baseline（已实现）。** 继续接受 PlayCanvas voxel 1.1 JSON/BIN 与 ZIP，
   保留既有 Y-rotation adapter 和完整加载后再发布的行为。
2. **MCS core（规划中）。** 增加共享 Schema validation、decoded Page query、独立
   collision stream manager、region demand 与明确 readiness；该阶段不宣称 Package
   或 automatic spawn 已支持 MCS。
3. **Package binding（规划中）。** 在未来 Package Schema 中新增 typed MCS companion，
   认证并发布 index/bootstrap，而不下载全部 Page；继续读取 legacy Package。直接应用
   authored MCS `resourceToPackage`，不使用 PlayCanvas adapter。
4. **Walk integration（规划中）。** 在受约束运动前请求 current capsule 与 swept capsule
   的 coverage。将 PlayCanvas-specific automatic lattice search 替换为格式无关 spawn
   contract；在该 contract 完成前，也可以只使用应用明确提供的候选点。
5. **Viewer 与 diagnostics（规划中）。** 分别公开 bootstrap、demand、ready、failure、
   cache 与 cancellation 状态，不把 bootstrap 展示为 Walk readiness。切换或移除
   collision 时释放对应 lease。

现有 movement core 已消费 `CharacterCollisionQuery`，但 `TransformedCollision` 与
`spawn_near_voxel` 仍暴露 resident voxel 假设。迁移应保留当前 PlayCanvas 实现作为一个
backend，而不是原地替换其 data layout。

## 7. 验收门槛

在完成以下边界验证前，MCS 不能标记为 supported：

- canonical header/index/Page validation 能拒绝 overflow、range overlap、超限 decode
  声明、未知版本与 digest mismatch；
- 同一 fixture 的 resident 与 MCS encoding 在 point、ray、sphere、capsule overlap 与
  capsule cast 上结果一致，包括 Page 边界；
- missing Page、stale generation 与已释放 demand 永远不会报告 clean space；
- 并发且重叠的 demand 共享 read 与 pin；配置 CPU budget 或 memory pressure 只回收
  unpinned Page；
- file 与 HTTP range transport 只加载有界 bootstrap，不会在首次 region query 前获取
  完整大型 companion；
- Package rollback、clone/drop ownership、collision replacement 与失败 bootstrap 不会
  发布或保留 stale resource；
- coverage pending 时 Walk 保持阻塞或显式 fallback；完整 sweep closure ready 后能够无
  tunnelling 地跨越 Page 边界；
- legacy PlayCanvas file、transform、Package companion 与 Walk test 保持既有结果。

## 相关文档

- Gaussian 渲染 ownership 与独立碰撞边界 →
  [Gaussian Runtime 架构](/zh/architecture/gaussian-runtime)
- 当前 resident collision 与 Walk 用法 →
  [3DGS Viewer 导航](/zh/advanced/3dgs-viewer-navigation)
- MGS 视觉流式生命周期 →
  [3DGS 流式加载](/zh/advanced/3dgs-streaming)
