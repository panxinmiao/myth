# 地形文件格式草案 v0.1

状态：**草案 v0.1，已有 P0/P1 CPU 实现，尚无已发布兼容承诺**。日期：2026-10-18。配套：[系统设计](/zh/architecture/terrain-system) · [实施计划](/zh/architecture/terrain-roadmap) · [实现与验证记录](/zh/architecture/terrain-p0-p2-validation)。

当前 `myth_terrain` 提供根/目录/页 codec、规范化 JSON 样本导入、source→cooked 构建、完整网格检查和原子根发布工具。具体命令见[地形工具](/zh/guide/terrain-tools)。P3–P5 运行层继续使用本契约，见[联合验证记录](/zh/architecture/terrain-p3-p5-validation)。规范中的后续地表内容、运行调度和画面要求不因 CPU 工具存在而自动成立；运行时接入与验收以验证记录为准。

本规范的 MUST（必须）、MUST NOT（禁止）、SHOULD（建议）用于约束 reader、writer 和 cooker。当前实现已通过核心夹具与独立审查，冻结的是未发布的 draft v0.1 契约。本文字段示例不代替完整有效资产；可加载夹具由 `myth-terrain fixture` 生成。

## 1. 文件族与设计边界

| 文件 | 职责 | 数据性质 |
| --- | --- | --- |
| `.myth-terrain` | UTF-8 JSON 根描述：身份、网格、材质层、容器引用 | 小型、可原子替换的快照入口 |
| `.myth-terrain-region` | 固定二进制头、页目录、独立压缩 payload | 不可变、可 Range 读取 |
| 制作工程与构建配方 | 输入来源、编辑图层、样条、导入设置、撤销和依赖数据库 | 不属于运行包的强制格式 |

一个逻辑地形可以引用多个普通 Region 容器和一个同格式 overview 容器。文件包装位置不是页身份。运行时不要求将整个容器读入内存。

根文件分为 `source` 与 `cooked` 两个 profile：

- `source` 是规范化可编辑网格快照，只有 LOD0；编辑器可在其外保存非破坏图层和生成工程。
- `cooked` 保存可独立读取的多级运行数据；其 LOD0 是运行时查询权威，高层为派生表示。

同一份 source 的导入来源与高精度原文件可以保留，不能把一次整数量化描述为无损导入。源码工程、运行包、游戏存档各自独立。

v0.1 支持有限矩形基础 Tile 地址域；域内目录完整，实际不覆盖的区域用 `OUTSIDE` 明确表达。**缺失页不表示稀疏空地。** 不引入隐式区域、省略常量页、共享压缩字典或依赖前页才能解码的差分链。未来物理稀疏索引需要另行定义。

## 2. 通用数据规则

- 根 JSON 无 BOM、采用 UTF-8；拒绝重复键、非有限数值及未知的普通字段。扩展只能放入约定的 `extensions`。
- 二进制多字节标量统一 little-endian，不依赖 Rust 内存布局、`usize`、结构体 padding 或 serde 二进制默认行为。
- 二进制浮点为 IEEE 754 binary64；要求有限，误差字段非负，writer 将零写为正零。
- JSON 中 i64/u64 字段使用规范十进制字符串：不带 `+`，除 `0` 外不含前导零，禁止 `-0`。u32 及更小整数使用 JSON number 且必须为整数。
- UUID 使用标准小写连字符字符串；SHA-256 使用 64 个小写十六进制字符。
- 所有乘法、加法、位移、地址推导及分配长度先进行 checked arithmetic；实现可以使用 i128/u128 中间量，但最终必须落在声明范围。
- 必需数值范围包括：LOD 为 0–30；全局基础 cell/样本地址及重建高度 tick 的绝对值不超过 `2^50`。这是 v0.1 可验证数值域，不是对任意设备世界尺度的承诺。

有限输入不保证有限计算结果。从地址、tick 和网格参数推导的米制坐标、包围范围及误差也必须有限；验证器在发布或使用相应索引/页之前检查。AABB 对角线使用防溢出的范数计算，无法形成有效有限界的资产拒绝。全局坐标不要求直接可用 f32 表示，运行时先进行局部原点转换。

## 3. 根描述

### 3.1 字段

| 字段 | 类型 | 约束与语义 |
| --- | --- | --- |
| `format` | string | 固定 `myth-terrain` |
| `version` | object | `{major: 0, minor: 1}` |
| `profile` | string | `source` 或 `cooked` |
| `dataset_id` | UUID | 地形的稳定逻辑身份 |
| `revision_id` | UUID | 一份不可变根快照的身份；内容改变必须更换 |
| `grid_id` | UUID | 网格契约身份；轴、单位、间距、N/W/K 或高度步长改变时更换 |
| `grid` | object | 见下一节 |
| `base_tile_bounds` | object | `min_x/min_z/max_x_exclusive/max_z_exclusive`，i64 字符串；非空矩形 |
| `layers` | array | 至少一层，按 `id` 递增，见材质节 |
| `regions` | array | 全部与基础地址域相交的 Region，按 `(z,x)` 递增，无重复 |
| `overview` | ContainerRef 或 null | cooked 且 `max_lod > region_lod` 时必须存在；其他情况为 null |
| `build` | object 或 null | source 为 null；cooked 必需，见构建身份 |
| `required_payloads` | array | 全资产必需 kind/schema/compression 组合汇总，用于加载前兼容性检查 |
| `content_refs` | array | 可为空；外部地表内容的空间关联，不是内置内容 codec |
| `extensions` | object | 可为空；命名空间到扩展描述的映射 |

`grid` 的字段固定为：

| 字段 | 类型 | v0.1 规则 |
| --- | --- | --- |
| `tile_cells` | u32 | N，32–1024 的 2 次幂；默认 256 |
| `weight_cells` | u32 | W，1–2048 的 2 次幂，独立于 N，可大于 N；默认 256 |
| `cell_size_m` | 两个 f64 | X/Z 基础 cell 间距，有限且严格大于 0 |
| `height_quantum_m` | f64 | 一个整数高度 tick 的米数，有限且严格大于 0；推荐起点 0.01 |
| `region_lod` | u32 | K，0–10；Region 覆盖 `2^K × 2^K` 基础 Tile；推荐 3 |
| `max_lod` | u32 | source 必须为 0；cooked 为 0–30，由发布数据规模决定 |

轴向固定为右手 XZ 平面、Y 向上，单位为米，不在每个 Region 重复定义。根不保存当前相机原点或任意世界 TRS；场景的高精度地形锚点负责世界摆放。`cell_size_m` 允许 X/Z 不同，公式必须分别使用两个值。

所有数据按局部地形网格定位；同一数据集的 Region 不能旋转/缩放。`max_lod` 不属于网格身份：允许为同一网格增加粗层，但必须发布新 revision。

### 3.2 ContainerRef 与 RegionRef

```text
ContainerRef {
    uri: string,
    byte_length: u64 十进制字符串,
    index_byte_length: u64 十进制字符串,
    index_sha256: SHA-256 hex
}

RegionRef {
    x: i64 十进制字符串,
    z: i64 十进制字符串,
    container: ContainerRef
}
```

URI 按根描述的位置解析；相对 URI 和已配置 reader 支持的绝对 URI 都可以使用。writer 优先输出可移植相对引用。格式不会自行访问未配置的网络协议，打包工具应按依赖图收集文件，不复制本机任意路径。每个 ContainerRef 必须引用不可变字节内容；服务器同 URI 更新字节会因索引或页摘要不符失败。

容器里不保存 `revision_id`，使新根可以复用未变化的旧容器。索引前缀摘要将该根绑定到确切的页键、布局、误差和 payload 摘要；URI 只是定位信息。`grid_id`/网格参数与容器必须由 cooker 的验证步骤绑定，运行时按根参数严格检查长度和路由。

### 3.3 层表与材质绑定

```text
Layer {
    id: u32,
    name: string,
    material_slot: string,
    uv_period_m: [f64, f64]
}
```

`id` 在 dataset 内稳定且唯一，删除后不复用为另一个含义。`material_slot` 是非空槽名，场景实例将它绑定到已有材质 AssetId；槽名不等于运行 Handle。多个层可以共享槽，但仍是不同层身份。`uv_period_m` 两轴有限且大于 0，UV 原点固定在数据集局部 `(0,0)`，原点迁移不改变 UV。

v0.1 每个 WGHT 样本明确提供权重，不用缺失页表示默认材质。导入器的默认层必须烘焙成单层 palette 和全 255 权重。未绑定被使用的槽属于依赖错误；可显式启用诊断材质预览，但不得记录为完整加载成功。

### 3.4 构建与外部内容

cooked 的 `build` 包含以下字段：

```text
source_root_sha256: 规范化 source 根文件原始 UTF-8 字节的 SHA-256
cooker: 非空工具标识
cooker_version: 非空实现版本
recipe_sha256: 本次规范化配方文件原始字节的 SHA-256
```

源根摘要通过 ContainerRef 的索引摘要进一步绑定源页，不要求把整个制作工程内联。配方文件由制作工具保留；必须记录编码器实现/版本、压缩参数、导入转换、舍入与 target profile。重复构建确定性以相同输入字节和配方为前提。`revision_id` 可以在发布时分配，因此确定性 payload 不等于每次发布根 JSON 的 UUID 相同。

`required_payloads` 每项为 `{kind: 四个可打印 ASCII 字符, payload_schema: u16, compression: u32}`，按 `(kind,payload_schema,compression)` 排序、无重复，最多 4096 项。它必须等于全部容器中 REQUIRED 目录项的组合集合；完整验证器核对这个等式。reader 在激活前检查根汇总，不必为了识别必需 codec 读取所有 Region。读取到未在汇总声明的 REQUIRED 组合属于 InvalidAsset；已声明但不支持的组合在根检查阶段即为 Unsupported。三个核心 payload schema 1 的合规 reader 必须支持其完整标量编码，包括 HGHT 的 u16/u32。

`content_refs` 条目为 `{id, kind, version, required, uri, sha256, bounds_base_cells}`。id 为 UUID；kind 为命名空间字符串；version 为正 u32；required 为 bool。bounds_base_cells 为具名对象 `{min_x, min_z, max_x_exclusive, max_z_exclusive}`，各值为 i64 字符串，表示使用本地基础 cell 地址的非空、数值域有效的半开矩形。该范围仅用于依赖与候选筛选，不证明资源内部所有物体都严格限制在地表高度范围。

未知且 required 的内容类型阻止完整资产激活；未知 optional 内容可在明确报告后跳过。已知但暂未加载的内容不等于不存在。核心 v0.1 的三个 payload codec 保持不变；P6–P8 实现另行版本化的 `myth.surface-content` version 1 和 `myth.linear-content` version 1，两者均允许 `required: true`。其他 kind/version 组合不会因为名称相似而获准。两个 sidecar 的具体合同见本文第 13 节；原有 reader 若不支持它们，应按 required 规则拒绝，而不是假装已经加载草木或桥梁。

### 3.5 根结构示意

下面是字段示意，不是可加载测试资产；摘要与 URI 必须由实际 writer 计算，禁止将示例中的占位值作为有效摘要。

```json
{
  "format": "myth-terrain",
  "version": { "major": 0, "minor": 1 },
  "profile": "cooked",
  "dataset_id": "11111111-1111-4111-8111-111111111111",
  "revision_id": "22222222-2222-4222-8222-222222222222",
  "grid_id": "33333333-3333-4333-8333-333333333333",
  "grid": {
    "tile_cells": 256,
    "weight_cells": 256,
    "cell_size_m": [1.0, 1.0],
    "height_quantum_m": 0.01,
    "region_lod": 3,
    "max_lod": 1
  },
  "base_tile_bounds": {
    "min_x": "0", "min_z": "0",
    "max_x_exclusive": "2", "max_z_exclusive": "2"
  },
  "layers": [
    { "id": 1, "name": "grass", "material_slot": "ground_grass", "uv_period_m": [2.0, 2.0] }
  ],
  "regions": [
    {
      "x": "0", "z": "0",
      "container": {
        "uri": "regions/example.myth-terrain-region",
        "byte_length": "<writer output>",
        "index_byte_length": "<writer output>",
        "index_sha256": "<writer output>"
      }
    }
  ],
  "overview": null,
  "build": {
    "source_root_sha256": "<writer output>",
    "cooker": "myth-terrain-cook",
    "cooker_version": "0.1.0",
    "recipe_sha256": "<writer output>"
  },
  "required_payloads": [
    { "kind": "COVR", "payload_schema": 1, "compression": 0 },
    { "kind": "HGHT", "payload_schema": 1, "compression": 0 },
    { "kind": "WGHT", "payload_schema": 1, "compression": 0 }
  ],
  "content_refs": [],
  "extensions": {}
}
```

此例基础域有 4 个 LOD0 页坐标和 1 个 LOD1 页坐标，每个坐标具有三个核心 payload，因此目录有 15 项。LOD1 页仍有 N×N cells，但每个 cell 的基础跨度为 2。

## 4. 页地址与容器路由

### 4.1 PageKey

```text
PageKey = (kind: FourCC, lod: u32, x: i64, z: i64)

基础 cell 覆盖范围：
X = [x*N*2^lod, (x+1)*N*2^lod)
Z = [z*N*2^lod, (z+1)*N*2^lod)
```

x/z 是**该 LOD 的页坐标**，不是 LOD0 Tile 坐标，也不是包装文件内的数组下标。核心 kind 为 `HGHT`、`COVR` 和 `WGHT`；扩展 kind 遵循第 10 节兼容规则。包内 PageKey 唯一；数据集内同 key 只能由路由规定的一个容器提供。

source 只包含 LOD0。cooked 在每个 `0..max_lod` 上，对所有与基础地址域相交的页坐标提供三个核心条目。基础域边界不要求与较粗页对齐，因此粗页可以部分覆盖域外。

### 4.2 路由

```text
L <= K：
    d = 2^(K-L)
    rx = floor_div(x, d)
    rz = floor_div(z, d)
    查询 regions[(rx, rz)]

L > K：
    查询 overview
```

K 为 region_lod。LOD K 的一页恰好覆盖一个 Region；更粗的页放入 overview，不在多个 Region 重复保存。负数除法向负无穷取整，例如 K=3、L=0、x=-1 对应 rx=-1。

root 只列与基础矩形域相交的 Region；列出但读取失败是错误。根外 Region 没有本数据集覆盖。域内目录必须完整，即使某页所有 COVR 都为 OUTSIDE，也必须有可验证的核心条目。避免把不存在、未加载和作者删除混为一谈。

## 5. 高度、三角形和边界

### 5.1 统一整数高度格

```text
height_tick = base_tick + unsigned_delta
height_m = height_tick * height_quantum_m

global_sample_x = (page_x*N + i) * 2^lod
global_sample_z = (page_z*N + j) * 2^lod

local_x_m = global_sample_x * cell_size_m[0]
local_z_m = global_sample_z * cell_size_m[1]
index = j*(N+1) + i
```

每页 `(N+1)²` 个样本，i/j 为 `0..N`，X 为连续存储方向，Z 为行方向。所有页共用高度步长；每页 base_tick 可不同。delta 为非负 u16 或 u32，base_tick 为 i64，重建须检查溢出及数值域。

导入到整数格时采用 round-to-nearest、ties-to-even；记录输入转换与最大量化误差。量化步长为 q 时，非溢出四舍五入误差不超过 q/2。u16 覆盖 65535q 的页内高差，例如 q=0.01 m 时为 655.35 m。超出时升级 u32；u32 仍不够则拒绝该配方，不能静默换局部步长。

writer 取该页全部有效存储样本的最小 tick 为 base_tick，选择可容纳差值的最小编码。源和粗页在同一全局采样位置 MUST 使用同一 tick。不同 base 不妨碍共享边缘精确比较。

v0.1 粗高度采用基础样本的精确抽取，不滤波、不再次量化。粗页超出基础矩形域的样本，将坐标逐轴 clamp 到闭合基础顶点域取值。域内被标为 OUTSIDE/HOLE 的样本仍必须具有有限有效 tick，不能以 NaN 或特殊整数表示无面。

### 5.2 固定三角面

每个 cell 的四角定义为 `v00=(i,j)`、`v10=(i+1,j)`、`v01=(i,j+1)`、`v11=(i+1,j+1)`。对角线固定 `v00—v11`，Y 向上面的索引绕序为：

```text
(v00, v01, v11)
(v00, v11, v10)
```

cell 内归一化位置 u/v：

```text
u >= v: h = (1-u)*h00 + (u-v)*h10 + v*h11
u <  v: h = (1-v)*h00 + (v-u)*h01 + u*h11
```

基础高度查询与碰撞采用此三角插值，不使用双线性几何曲面。渲染 LOD morph/stitch 为派生近似，不能修改 LOD0 查询权威。

N=256 时整页有 66,049 个顶点，超过 u16 索引的完整范围。整页 Mesh 必须使用 u32 索引，或按较小 Patch 拆分；不能把文件中 u16 高度编码误解为 u16 顶点索引约束。

### 5.3 边界归属

逻辑 cell 所有权采用半开区间，精确位于内部边界的点归入正方向 cell；位于数据集最外侧闭合顶点边界的表面查询可显式取最后一个内侧 cell。碰撞范围查询采用闭合覆盖，可能同时需要两侧。

共享高度与权重在编辑逻辑中只有一个全局样本，磁盘页中的重复边只是副本。保存时同步所有关联页；不一致即校验失败，禁止任意挑一边覆盖另一边。跨 LOD 公共采样点也遵守此规则。法线 halo 是派生读取，不产生新的可编辑样本。

## 6. COVR：表面覆盖与洞

每 cell 2 bits：

| 值 | 名称 | 含义 |
| --- | --- | --- |
| 0 | SOLID | 对应全部基础 cells 为实体 |
| 1 | HOLE | 对应全部基础 cells 为作者洞口 |
| 2 | OUTSIDE | 对应全部基础 cells 不属于本数据集的表面 |
| 3 | MIXED | 子覆盖分类不一致或包含 MIXED |

LOD0 禁止 MIXED；基础地址域内部允许显式 OUTSIDE 表示数据集的非矩形实际覆盖。域外 cell 必须为 OUTSIDE。粗 cell 由 2×2 子 cell 归约：四者相同且不是 MIXED 时保留其状态，否则为 MIXED。

只有 SOLID 生成两个三角形。其他三类都不出面。MIXED 保守省略可能扩大洞、缩小地形边缘，甚至使细长实体在远景完全消失；**不承诺粗层保留精确洞轮廓**。接缝几何不能跨过这些被省略区域补面。

页面的 `coverage_error_m` 是被省略 MIXED 区域的空间不确定范围上界。v0.1 cooker 对包含任意基础 SOLID 的每个 MIXED cell，取其基础几何 AABB 三维对角线长度，页面取最大值；没有此类 cell 时为 0。该范围包括竖向高差。它不是粗细表面的 Hausdorff 距离，也不是“地面仍然存在”的保证。

选择器投影这个不确定范围来决定细化；相机进入其范围、精确拾取或角色活动时必须取得对应 LOD0。预算无法满足时显式等待/降级，不能把扩大洞的粗视觉当作精确可通行面。

## 7. WGHT：权重采样

每页 `(W+1)²` 个样本，覆盖与同 PageKey 的高度页相同的空间范围：

```text
global_weight_x = (page_x*W + i) * 2^lod
global_weight_z = (page_z*W + j) * 2^lod
global_base_cell_x = global_weight_x * N / W
global_base_cell_z = global_weight_z * N / W
weight_index = j*(W+1) + i
```

权重拥有自己的整数采样格；上式 `N/W` 是有理尺度映射，禁止整数截断。W>N 时权重可细于几何，例如 N=256、W=1024、基础 cell=1 m 时权重间距为 0.25 m。世界/局部坐标换算先在整数或有理格中减去锚点，再转浮点；基础权重格地址同样受 `2^50` 数值域约束。

基础权重只在自身 W 格上有权威样本，粗权重从这个格精确抽样，不要求落在高度顶点上。v0.1 不做未定义的 mip 过滤。以后引入过滤需版本化其构建规则及边界要求。

palette 是严格递增、无重复的 LayerId 列表，每个 id 必须存在于根层表。采用 layer-major 的 u8 平面；每个样本所有层的整数权重总和 MUST 为 255，不存在全零的隐式含义。未在 palette 中出现的层权重为 0。

同 LOD 相邻页按 LayerId 对齐后比较共享边；不同 palette 下标不能直接比较。跨 LOD 的公共采样点也必须一致。页在基础域外的权重按闭合基础权重域 clamp；OUTSIDE 是否出面仍由 COVR 决定。

材质权重使用双线性插值，按 `weight/255` 解释；几何仍用三角插值。插值后全部层之和为 1。renderer 按纹理中心映射 `(u*W+0.5)/(W+1)`，u 为页内 `0..1` 空间位置；不能直接把边界位置当作纹理边缘而遗漏半 texel 约定。额外过滤需要从邻页构造一致 gutter，不能在分块边界独立重复错误的边缘颜色。

文件编码最多允许每页 256 层以限制分配；这不是 renderer 同时采样 256 层的承诺。运行 profile 可以更严格；不支持时显式报告，或通过另有记录的离线裁减配方生成新资产。

## 8. Region 二进制布局

### 8.1 Header：48 bytes

| Offset | Bytes | 类型 | 字段/值 |
| ---: | ---: | --- | --- |
| 0 | 8 | bytes | magic：`MYTHTRG\0` |
| 8 | 2 | u16 | major=0 |
| 10 | 2 | u16 | minor=1 |
| 12 | 4 | u32 | header_bytes=48 |
| 16 | 8 | u64 | directory_offset=48 |
| 24 | 4 | u32 | directory_count |
| 28 | 4 | u32 | directory_entry_bytes=120 |
| 32 | 8 | u64 | file_bytes |
| 40 | 8 | u64 | directory_bytes=`directory_count*120` |

目录紧随 Header。`index_byte_length = 48 + directory_bytes`，必须与根 ContainerRef 一致。file_bytes 必须与根 byte_length 和传输返回的完整长度信息（若提供）一致。禁止任意指针或隐含尾部目录。

### 8.2 DirectoryEntry：120 bytes

| Offset | Bytes | 类型 | 字段 |
| ---: | ---: | --- | --- |
| 0 | 4 | FourCC bytes | kind |
| 4 | 2 | u16 | payload_schema=1 |
| 6 | 2 | u16 | flags；bit0=REQUIRED，其余为 0 |
| 8 | 4 | u32 | lod |
| 12 | 4 | u32 | compression：0=RAW，1=ZSTD |
| 16 | 8 | i64 | page_x |
| 24 | 8 | i64 | page_z |
| 32 | 8 | u64 | payload_offset，相对容器首字节 |
| 40 | 8 | u64 | stored_bytes |
| 48 | 8 | u64 | decoded_bytes |
| 56 | 32 | bytes | SHA-256(decoded payload) |
| 88 | 8 | i64 | min_height_tick |
| 96 | 8 | i64 | max_height_tick |
| 104 | 8 | f64 | height_error_m |
| 112 | 8 | f64 | coverage_error_m |

字段适用性：

| kind | min/max | height_error_m | coverage_error_m |
| --- | --- | --- | --- |
| HGHT | 包围本页覆盖的基础高度及已存储样本 | 粗层保留 SOLID 面相对 LOD0 的最大竖向偏差上界 | 必须为 0 |
| COVR | 都为 0 | 必须为 0 | 第 6 节定义的覆盖不确定范围 |
| WGHT | 都为 0 | 必须为 0 | 必须为 0 |

HGHT bounds 不能只取粗样本 min/max，否则可能漏掉未采到的山峰。包含 holes/OUTSIDE 的有效高度可以使包围盒稍松。`min <= max`；LOD0 的 height_error 为 0。没有任何保留 SOLID cell 时 height_error 为 0，覆盖风险由 COVR 单独表达。

height_error 相对**已经量化的 LOD0**，不包含导入源到整数格的初次量化误差。v0.1 嵌套采样和固定对角线下，可在所覆盖基础三角网格上计算粗/细分片线性高度差的极值；实现必须证明其采样集合足以界定极值，或使用经过验证的保守上界。不能把未经说明的经验值当作可靠误差。

目录按 `(lod, page_z, page_x, kind)` 升序排列，kind 按原始 4 字节字典序比较。禁止重复 PageKey。三个核心条目均必须置 REQUIRED，即使数据是常量也不省略。

payload 按目录顺序存储。首个 payload 的 previous_end 为 index_byte_length，后续为前一 payload 的末尾；每项必须满足 `payload_offset = align_up(previous_end, 8)`，只允许 0–7 字节最小填充，所有填充字节由 writer 写 0。不得与索引或其他 payload 重叠，也不得插入任意长度空隙。最后一个 payload 的末尾等于 file_bytes，不含隐藏尾部数据。索引检查器只接受根描述在该 Region/overview 位置声明的 ContainerRef，并验证索引摘要；完整检查器另验证填充字节为零，Range reader 不为检查无语义填充而下载整个文件。

### 8.3 HGHT payload

| Offset | 类型 | 内容 |
| ---: | --- | --- |
| 0 | i64 | base_tick |
| 8 | u32 | delta_encoding：1=u16，2=u32 |
| 12 | 数组 | `(N+1)²` 个对应宽度的 unsigned delta，行主序 |

精确解码长度为 `12 + (N+1)² * delta_width`。禁止内部额外 padding。逐项检查 base+delta、数值域与目录 bounds；完整构建检查还验证邻接重复样本和跨 LOD 公共点。

### 8.4 COVR payload

精确长度为 `ceil(N*N/4)` bytes。cell k=`j*N+i` 存于 `byte[k/4]` 的低位起第 `2*(k%4)` 到其后一位。未使用的尾 bits 必须为 0。没有内部头；N 来自根契约。不得用图像颜色空间或有损压缩解释这些 bits。

### 8.5 WGHT payload

```text
offset 0:                         palette_count: u32
offset 4:                         palette[palette_count]: u32
offset 4 + 4*palette_count:        planes: u8[palette_count][(W+1)²]
```

精确长度为 `4 + 4*palette_count + palette_count*(W+1)²`。palette_count 为 1–256 且不超过根层数；检查它与解码长度、层 ID 和每样本权重和。建议 writer 去除整页为零的层，但不得删除共享边上非零的层。

### 8.6 压缩与摘要

RAW 要求 stored_bytes=decoded_bytes。ZSTD 为单个完整、无外部字典的 frame，无串联 frame 和多余尾字节；输出大小必须精确等于 decoded_bytes。解码前设置输出与窗口上限，不能先全量解压再检查大小。

SHA-256 覆盖完整解码 payload，包括其内部头和 palette，不包含块间填充。压缩参数变化可能改变 stored bytes，但不改变相同 payload 的摘要。v0.1 cooker 固定编码器版本与配方；压缩率和逐位跨平台一致性需实测。

## 9. 随机读取与验证链

```text
可信来源/明确接受的 root 快照
  → index_sha256 绑定 Header + 整个目录
  → 目录中的 payload SHA-256
  → 单页精确解码数据
```

读取步骤：

1. 在 root 大小上限内解析并验证字段、引用、required_payloads、必需外部内容/扩展和路由范围，固定本次 revision。
2. 根据 ContainerRef 的 `index_byte_length` 做 Range 读取；先检查配置上限，再分配。
3. 验证索引前缀 SHA-256，解析固定 Header 与目录，检查字节数、键、排序、范围、路由及已知必需功能。
4. 对选定 payload 发起 Range；按预算解压，验证实际长度和解码摘要。
5. 校验 payload 的语义和当前请求 generation，再发布 CPU-ready；GPU-ready 由另一个提交阶段决定。

`index_sha256 = SHA-256(file[0:index_byte_length])`。不要求先读取整个 Region 来验证全文件摘要。root 自身的来源信任、HTTPS/项目依赖校验由应用负责；这些摘要证明引用内容一致，不能把任意输入变成可信作者数据。

按需结构检查不能在未读取全部页时证明所有边界、跨层误差或 bounds 正确。发布前完整验证器必须遍历所有受影响依赖；运行时只对已读内容执行可证明的检查，不能把“摘要通过”写成“地形几何正确”。

根能力汇总允许启动时预检声明的兼容性，不能证明未读取容器诚实遵循汇总。后续读到违反根契约的内容时，标记该 revision 无效并停止激活其新页；保留另一份已验证快照或进入明确故障状态，不能将故障区域改为空地。

## 10. 错误、兼容和资源上限

### 10.1 状态区别

| 情况 | 结果 |
| --- | --- |
| root 明确的基础地址域之外 | 本数据集无覆盖，不意味着世界没有其他几何 |
| 已验证 COVR=HOLE/OUTSIDE | 作者定义的无地形表面 |
| 存在于目录但未加载 | NotResident；碰撞适配为 Unavailable |
| 域内应有的核心目录项缺失 | InvalidAsset |
| 网络/文件读取失败 | I/O 错误，可按策略重试；不能转换为空地 |
| 长度、摘要、编码或边界错误 | InvalidAsset；不得激活该数据 |
| 请求过期或源 revision 改变 | 丢弃结果，保留当前有效快照 |

REQUIRED 的含义是“解释这个资产必须支持该数据”，不是立即把所有必需页加载到内存。

v0.1 reader 只接受明确实现的 `(major,minor)`；未来次版本也不能自动当兼容。核心缺失、核心被标 optional、未知 flags 位、未知 required kind/schema/compression 都拒绝。未知 optional 项可以在检查通用范围和预算后跳过；不因它不可解码而假称已验证其 payload 语义。

`extensions` 中每项为 `{version: u32, required: bool, data: object}`，名称必须有命名空间。未知 required 扩展拒绝，未知 optional 扩展可跳过。writer/editor 遇到未知扩展时只能原样保留未修改资产，或拒绝需要理解其依赖的重写；不能编辑高度后默默保留可能已失效的未知派生数据，更不能静默丢弃。

### 10.2 建议的 v0.1 硬上限

这些是输入处理上限；设备/应用可以配置更低值并明确报告 Unsupported/BudgetExceeded。

| 对象 | 上限 |
| --- | ---: |
| root UTF-8 字节 | 16 MiB |
| RegionRef 数量 | 65,536 |
| 根材质层数 | 65,536 |
| 单容器索引前缀 | 64 MiB |
| 单容器条目数 | 受索引长度公式限制，拒绝超限 |
| 单压缩 payload | 64 MiB |
| 单解码 payload | 64 MiB |
| ZSTD 解码窗口 | 64 MiB |
| 单 WGHT palette | 256 层，并满足解码字节上限 |
| content_refs 数量 | 65,536，并受 root 总字节限制 |

上限互相取最严格者，例如 N/W=1024 且 256 层的 WGHT 超过单页预算，因此该组合无效。容器总长使用 u64，不据此一次分配整容器；传输 backend 必须明确拒绝其不能精确表示/寻址的范围。

JSON 深度建议最多 32，单字符串最多 16 KiB；实现还应限制累计元数据分配。网络解压、目录遍历和完整验证应有取消点和工作量统计。

## 11. 构建、更新和持久化

构建配方在工程侧记录完整导入设置、数值实现、共享样本规则、压缩参数和目标 profile。source 的层/网格变更通过新快照发布；同 dataset 内 LayerId 不重用，grid 语义改变则更新 grid_id 并要求实例/游戏状态执行明确迁移。

v0.1 的 source→cooked 转换必须保留 dataset_id、grid_id、基础域、N/W/K、间距、高度步长和层定义。LOD0 重建后的整数高度、COVR 和按 LayerId 对齐的权重逐值相同；可以改变 palette 的零层省略、容器 URI、压缩方式和包装字节。profile、revision_id、max_lod、构建信息和必需 codec 汇总按产物更新。规范化外部内容引用的身份/语义保持一致，相对 URI 可以重定位。重采样、重新量化、裁减材质层等有损变换必须先产生新的规范化 source 快照，再构建 cooked；不能仅修改配方而继续声称 LOD0 无损对应旧 source。

证明这种对应关系的完整检查器需要取得摘要匹配的 source，并逐项比较。只有 cooked 包时可以报告结构与运行数据检查，不能报告已经验证 source/cooked 一致。网格参数变化必须使相关 bounds/error、法线和构建缓存失效；旧容器只有在新根参数下重新完成必要验证才可复用，不能仅凭 payload 摘要未变决定复用。

依赖闭包至少包括：被编辑的基础样本、共享边副本、邻域法线、父层高度/覆盖/权重、bounds/error、碰撞/导航与使用该输入的地表分布。不能仅按文件修改时间判断缓存有效。

发布流程：

1. 在新位置写入并完整验证改变的不可变容器；未变容器可以复用。
2. 创建引用这些确切索引摘要的新根，生成新的 revision_id。
3. 验证新根依赖可读，再原子替换当前根入口；网络发布先确认对象可读再切换引用。
4. 活动加载器继续持有旧快照，直到候选新快照达到激活条件；不得混用两份根的页。
5. 旧容器回收需要考虑活动读者、存档、撤销和恢复引用，作为独立操作执行。

运行时游戏状态只引用稳定 dataset/实例身份，不写入这个容器。未来地形 delta 修改层必须定义 base revision、重放/冲突语义、碰撞同步和持久化；当前 v0.1 不承诺该能力。

## 12. 完整性检查清单与格式演进

发布前检查器必须覆盖以下行为，而非仅验证 Header 常量：

- 所有有效页坐标存在三个核心条目，路由唯一、域外部分明确。
- 目录及 payload 大小、范围、压缩边界和摘要一致；恶意长度不能造成无界分配。
- 重建整数高度不溢出；共享边、四页交点、跨 Region 和跨 LOD 公共样本一致。
- LOD0 无 MIXED；粗覆盖严格归约，SOLID 不跨越基础 holes/OUTSIDE。
- palette 身份正确、所有权重和为 255；边界按 LayerId 对齐一致。
- bounds 包含基础数据，height_error 与 coverage_error 有独立计算依据。
- source 与 cooked 单向关联，所有派生数据对应同一源快照和配方。
- 更新失败保留旧根；局部读取可验证且不会隐式下载全容器。

未来可增加压缩 codec、过滤权重、精细洞边界几何、物理稀疏索引及内容页类型，但必须明确版本和旧 reader 行为。虚拟纹理、具体 GPU buffer 布局、渲染算法和业务存档不应成为此格式的隐含依赖。

实施顺序和测试证据要求见[分阶段计划](/zh/architecture/terrain-roadmap)。

## 13. 已实现的外部内容合同

P6/P8 sidecar 为独立 UTF-8 JSON，使用严格字段校验和独立整数 `version: 1`。它们不使用 Region 的 FourCC/HGHT/COVR/WGHT 布局，不改变核心容器版本。所有摘要均为原始文件字节的 SHA-256，编码为 64 个小写十六进制字符。UUID 必须非空且为规范小写带连字符形式；整数地址使用规范十进制字符串，避免 JSON 使用者先将大地址转换为浮点。

每份 manifest 对应 root 中一个 ContentRef。`id` 等于 manifest 的 namespace；`uri` 指向 manifest；`sha256` 绑定其字节；`bounds_base_cells` 等于所有内容页半开范围的包围矩形。`dataset_id`、`terrain_grid_id` 和 `cell_size_m` 必须匹配所绑定地形。独立几何可以有桥面/洞壁等垂直范围，root 的水平关联范围不声明其高度。

### 13.1 草石树 source 与 cooked

`ContentSource` 字段为 `{version,dataset_id,terrain_grid_id,kind,cell_span,recipe,prototypes,rules,cells}`。`kind` 为 `grass`、`rock` 或 `tree`，每份 source/manifest 只允许一种 kind。

| 对象 | 字段与语义 |
| --- | --- |
| `ContentRecipe` | `{namespace,version,seed}`；namespace 是稳定集合 UUID，version 为正 u32，seed 为 u64 十进制字符串 |
| `ContentPrototype` | `{id,kind,resource_uri,binding_slot,interactive,load_distance_m}`；id 为稳定 u32；资源 URI 属于制作依赖，binding_slot 由 Scene 显式提供 Geometry/Material |
| `ContentScatterRule` | `{id,prototype_id,candidate_stride,slots_per_candidate,density_multiplier,min_normal_y,scale_range}`；id 为稳定规则编号，不是排序后下标 |
| `ContentSourceCell` | `{cell,field_resolution,density,exclusion,authored}`；cell 为 `{x,z}` 十进制 i64 字符串；density/exclusion 为独立行主序 raster |
| `ContentAuthoredInstance` | `{id,prototype_id,position_base_cell,offset_m,yaw_radians,scale}`；id 为作者 UUID；XZ offset 属于一个基础 cell，Y 是相对地表偏移 |

`cell_span` 是每个内容单元沿 X/Z 覆盖的基础 cell 数，取 1–256 的 2 次幂；范围为 `[x*span,(x+1)*span) × [z*span,(z+1)*span)`。它可以小于 terrain Tile。field_resolution 为 1–256，数组长度严格为其平方；density 为 0–255，exclusion 只允许 0/1。candidate_stride 必须整除 cell_span，slots 为 1–16。源规范化按 prototype/rule ID、cell 和手工 UUID 排序，并拒绝重复身份。

`ContentManifest` 字段为 `{version,dataset_id,terrain_grid_id,kind,cell_span,cell_size_m,recipe,recipe_hash,prototypes,pages}`。prototypes 按稳定 ID 排序；pages 按 `(cell.x,cell.z)` 排序，无重复 cell。

每个 `ContentPageRef` 为 `{cell,uri,sha256,bytes,instance_count,input_digest,surface_digest}`。bytes 是 u64 十进制字符串。`input_digest` 绑定规则语义、该单元完整作者输入和 surface_digest；`surface_digest` 绑定该单元实际 LOD0 高度样本、覆盖、格距和高度量化，包含共享边样本。它不绑定全局 revision 或整份 terrain 页文件，因而可以证明局部缓存复用。

每个 `ContentPage` 为 `{version,cell,input_digest,instances}`。实例按 object_id 排序、无重复。实例字段为：

```text
object_id: 64 个小写十六进制字符的 ObjectId
prototype_id: u32
position_base_cell: [十进制 i64 字符串, 十进制 i64 字符串]
offset_m: [基础 cell 内 X 米偏移, 烘焙后 Y 高度, 基础 cell 内 Z 米偏移]
normal: 归一化向上 f32 三维法线
yaw_radians: 有限 f32
scale: 0.0001..=10000 的 f32
authored: bool
```

ObjectId 不由加载顺序、最终幸存候选列表或 worker 索引生成。程序化身份域为 `dataset + namespace + recipe version + stable rule ID + integer candidate grid + slot`；手工身份域为 `dataset + namespace + author UUID`。seed、过滤和姿态影响烘焙记录，兼容性通过 recipe_hash 单独约束。recipe_hash 包含算法标识、配方、规则以及 prototype `(id,kind,binding_slot,interactive)`；局部分布、资源 URI 重定位和加载距离不进入该状态兼容摘要。改变制作资源内容仍应由作者更新稳定 prototype 语义或配方版本，不能借路径复用暗中改变交互对象。

单 source 上限 64 MiB、4096 cells、256 prototypes、256 rules；候选工作量单 cell 不超过 1,048,576，单 bake 不超过 64M。单 manifest 上限 16 MiB、65,536 页；单 cooked cell 文件上限 4 MiB、16,384 实例；完整离线产物和依赖验证使用 512 MiB 页字节预算。运行的 source/CPU/在途限制可以更严格。先检查字节限额，再解码；不能仅检查最终实例数。

### 13.2 线性作者源与独立运行几何

`LinearContentSource` 字段为 `{version,dataset_id,terrain_grid_id,namespace,features}`；features 按作者 UUID 排序，定义重叠烘焙的稳定优先级。每个 `LinearFeature` 为：

```text
id: author UUID
kind: road | river | bridge | cave_wall
points: [{base_cell: [i64字符串,i64字符串], offset_m: [X偏移,Y高度,Z偏移]}]
width_m, shoulder_m, bed_depth_m, wall_height_m: 有限 f64
layer_id: 可选稳定 terrain LayerId
binding_slot: Scene 材质槽
```

控制点 XZ offset 必须留在基础 cell 内。Road 使用 width/shoulder，并可写地表权重；River 额外要求正 bed_depth，控制点 Y 定义水面；Bridge 只使用正 width；CaveWall 的 width/shoulder/bed_depth 为 0，以正 wall_height 向上延伸。Bridge/CaveWall 不接受地表 layer_id，不修改高度场。Road/river 不改 COVR；Road 可见面按基础 SOLID cell 裁分，不能默默填掉洞。

`LinearManifest` 字段为 `{version,dataset_id,terrain_grid_id,namespace,source_sha256,region_span,cell_size_m,pages}`。`source_sha256` 绑定规范化完整作者源；`region_span = tile_cells * 2^region_lod`。每个 `LinearPageRef` 为 `{region,uri,sha256,bytes,terrain_digest,vertex_count,triangle_count}`，region 同样采用 `{x,z}` 十进制 i64 字符串。counts 用于读取前预算准入，解码后必须与实际几何总数相等。

`LinearRegionPage` 字段为 `{version,region,meshes}`。每个 mesh 保存 `{author_id,source_segment,kind,binding_slot,collidable,origin_base_cell,origin_height_m,vertices,normals,indices}`。source_segment 是该作者折线段下标，author_id 在跨 Region 裁分后保持不变；共享端点由同一作者三角形裁分，不重新采样独立曲线。

vertices/normals 为 f32 三元组，indices 为 u32 三角索引。顶点 XZ 相对 Region 的整数 origin_base_cell，Y 相对独立 f64 origin_height_m。顶点必须处于所属 Region 闭边界，只有共享边界可重合，三角形面积不能通过重复所有权产生重叠复制。`collidable` 只允许 Bridge/CaveWall 为 true；Road 使用 terrain 权威地面，River 水面恒为 false。

v1 线性文件不保存作者展开 UV。当前 renderer 为全部线性网格生成 `uv`：Road/Bridge/River 使用数据集局部 XZ 投影，每 4 米重复；CaveWall 按面法线主轴使用 ZY 或 XY 垂直投影，同样每 4 米重复，主轴切换处允许投影接缝。XZ 相位先对整数 cell 地址做周期约减，再叠加 Region 内顶点；Y 从独立高度锚点取周期相位。跨 Region 与 origin rebase 不改变采样，远距离正负地址不会先转为绝对 f32。材质使用 Repeat 采样和保留整数重复周期的 UV 变换；任意非整数缩放、旋转或 Clamp 采样不在此无缝 profile 内。该 profile 支持已有带贴图 PhysicalMaterial，但不承诺沿曲线连续的弧长 UV 或艺术家专用展开；这些需要另行版本化的作者属性。

`terrain_digest` 绑定 Region 的 LOD0 HGHT/COVR/WGHT 及 tile/weight 分辨率、格距、量化。它不包含 publication revision、压缩或 max_lod。地形局部编辑后，旧 composition 不能凭原始页 SHA 正确就继续发布，必须重新验证这份地表依赖。

P9 修正 WGHT 的语义规范化：计算此摘要前移除页内全零的权重 plane，保留剩余层的稳定 ID 与权重字节。Source 保留的空层与 Cooked 压缩后的 palette 因此产生相同摘要，实际重绘仍会失效。无空层的旧 v1 摘要保持不变；验证器也接受旧 sidecar 对原始 payload 的精确摘要。旧 sidecar 若包含空层，在首次 Source→Cooked 转换前从原始未烘焙作者快照重新 bake composition 即可迁移，无需修改作者身份或 Region 几何。

线性 source 与 manifest 各最多 16 MiB；source 最多 1024 features、每 feature 2–4096 点、总点数 16,384。水平作者范围相对首点不超过 1000 km，Region 每轴物理范围不超过 16,384 m。单 Region 页最多 16 MiB、262,144 顶点及 262,144 三角形；离线输出最多 512 MiB，总采样/裁分工作量预算为 32M。当前是有界折线 ribbon/壁面 profile，没有水动力、道路导航或通用体积格式。

### 13.3 发布、迁移与应用状态边界

两个已知内容类型通过同一 root-last 发布规则接入：先原子安装不可变 sidecar 页及 manifest，验证所有依赖，再发布 terrain root。native offline publication 只接受无路径回退的相对本地引用；网络读取沿用 AssetReader 的地址和访问范围规则。未知 optional 引用可被 reader 识别为未知，但 cooker 不会猜测其重写方式，仍拒绝重写未知内容依赖。

草石树页名为 `<sha256>.myth-content-cell`，manifest 为 `<sha256>.myth-content`；线性页为 `<sha256>.myth-linear-region`，manifest 为 `<sha256>.myth-linear-content`。runtime 页面真实独立读取和释放，不通过读取完整世界后筛选实例来实现流式接口。

从 Scene IO v11 起，场景文件同时保存 terrain 实例 UUID 和内容资源绑定。应用状态文件为独立 `myth-terrain-content-state` version 1。采集/禁用集合按持久 terrain instance UUID 和内容 namespace 隔离。P6 键使用 recipe.version/hash；线性作者状态使用 manifest.version/source_sha256，ObjectId 由 namespace 和 author UUID 的固定域 SHA-256 生成。一座桥的所有 Region 片段共享一个禁用身份。来源升级不兼容时明确拒绝旧状态，应用必须显式迁移，不能静默删除记录。

这些记录不是 HGHT 的运行时编辑层，也不会写入不可变内容页。运行快照、origin epoch、GPU handle、取消 generation、碰撞 pins 均不属于作者文件或游戏持久身份。
