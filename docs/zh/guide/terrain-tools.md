# 地形离线工具

当前提供 native CLI `myth-terrain`，负责规范化样本导入、构建多 LOD 运行包、完整检查和发布。输入、源快照与运行包相互独立。格式仍是[草案 v0.1](/zh/architecture/terrain-format)，暂未承诺已发布兼容性。

## 生成可编辑样本

在仓库根目录运行：

```powershell
cargo run -p myth_terrain --bin myth-terrain -- fixture target/terrain-fixture
cargo run -p myth_terrain --bin myth-terrain -- check target/terrain-fixture/cooked.myth-terrain --source target/terrain-fixture/source.myth-terrain
```

`fixture` 只写入尚无同名输出的新目录，产生：

- `samples.json`：可直接编辑、可再次导入的完整数值样本。
- `source.myth-terrain`：只有 LOD0 的规范化源快照。
- `cooked.myth-terrain`：包含 LOD0、LOD1、LOD2 的运行包入口。
- `terrain-objects/`：以内容摘要命名的不可变容器。
- `recipe-<sha256>.json`：与 cooked 构建摘要对应的配方。

样本使用 N=32、W=64、K=1，包含负坐标、跨块坡面、孤立凸起、跨边界洞口、两个普通 Region 和一个 overview 容器。`--high-address` 生成位于约正负十亿 tile 地址的小数据集，不创建中间区域：

```powershell
cargo run -p myth_terrain --bin myth-terrain -- fixture target/terrain-high-address --high-address
```

## 导入实际高度样本

可以由测量工具、地形生成器或脚本输出 JSON，也可以编辑已有的 `samples.json`。高度不是固定的内置生成器参数；导入器读取实际数值数组。

| 字段 | 规则 |
| --- | --- |
| `tile_cells` | N，32–1024 的 2 次幂 |
| `weight_cells` | W，1–2048 的 2 次幂，可以高于 N |
| `tile_origin` | `[x,z]` 整数基础 tile 地址，支持负数 |
| `tile_count` | `[x,z]` 正整数 tile 数量 |
| `cell_size_m` | `[x,z]` 水平基础 cell 的米制间距 |
| `height_quantum_m` | 垂直量化步长，有限且大于零 |
| `heights_m` | 米制高度数组，行主序、X 连续；长度为 `(tiles_x*N+1)*(tiles_z*N+1)` |
| `coverage` | 可选，基础 cell 数组；0=实体、1=洞口、2=域内无覆盖；省略表示全部实体 |
| `layers` | 可选，按 id 排序的层定义；省略表示单个 `ground` 材质槽 |
| `weights` | 多层时必需；每层一个完整 W 格样本平面，u8 权重；同一位置所有层之和必须为 255 |
| `dataset_id`、`grid_id` | 可选的稳定 UUID；省略时生成新身份 |
| `region_lod` | 可选 K，默认 1 |

权重每层的长度为 `(tiles_x*W+1)*(tiles_z*W+1)`；层顺序与 `layers` 一致。W=2N 时，材质样本间距是几何 cell 的一半。JSON 交换输入中的地址是整数 number；发布根中的 i64/u64 地址则遵循格式的十进制字符串规则。

```powershell
cargo run -p myth_terrain --bin myth-terrain -- import survey.json terrain/source.myth-terrain
cargo run -p myth_terrain --bin myth-terrain -- cook terrain/source.myth-terrain terrain/cooked.myth-terrain --max-lod 2
cargo run -p myth_terrain --bin myth-terrain -- check terrain/cooked.myth-terrain --source terrain/source.myth-terrain
```

高度导入先除以量化步长，再采用最近值、正中取偶数的舍入。它不是无损浮点导入；需要保留原始精度时应保留 `survey.json` 或上游高精度文件。CLI 当前不直接解析 PNG、EXR、RAW；先由上游工具导出上述数值 JSON。高度超出数值域、页面不能用 u32 差值表达、权重错误或数组尺寸不符会明确失败。

`cook` 默认使用 ZSTD，可通过 `--raw` 保存不压缩的 payload。构建不允许覆盖输入 source 根。导入、构建可以更新指定的输出根，但不会删除旧容器。

## 完整检查与来源证明

`check` 遍历完整数据集，验证共享样本、粗层抽样、覆盖归约、权重身份、包围范围和误差上界。读取整个数据集是离线检查的职责，不是运行时加载方式。

不提供 `--source` 时，报告中的 `source_correspondence_verified` 为 `false`：只检查运行数据，不能证明它对应某份源快照。提供 source 后，还要核对原始 source 根摘要、网格身份/参数、基础域、层定义和所有 LOD0 数值。来源不匹配将失败。

## 运行可见流式示例

生成 fixture 后，使用现有 Mesh/PBR 路径查看地形：

```powershell
cargo run --example terrain_streaming --features terrain -- target/terrain-fixture/cooked.myth-terrain
```

默认是原生窗口和 OrbitControls 交互视图。相机 XZ 位置决定局部细化；窗口标题显示驻留页数、CPU 页字节和累计读取量。LOD0 为绿色，LOD1 为土黄色，LOD2 为灰蓝色；洞下的蓝色平面和橙色箱体用于检查覆盖、深度及阴影。这些诊断颜色不是多材质权重混合。

自动验证路径依次经过 overview、左侧、右侧、四块公共角、远处和删除实例，输出每阶段 PNG 与 `validation.json`，最后退出：

```powershell
cargo run --example terrain_streaming --features terrain -- target/terrain-fixture/cooked.myth-terrain --validate --output target/terrain-native
cargo run --example terrain_streaming --features terrain -- target/terrain-fixture/cooked.myth-terrain --headless --validate --output target/terrain-headless
cargo run --example terrain_streaming --features terrain -- target/terrain-high-address/cooked.myth-terrain --headless --validate --output target/terrain-high-headless
```

验证脚本要求输入具备示例的局部细化/卸载特征，建议先用随工具生成的 fixture；它不是任意数据集的容量基准。JSON 记录源根与 revision、渲染路径、实际页地址、I/O 范围、CPU 页与 Geometry 字节、GPU 几何缓存 Buffer 字节、图像尺寸与摘要。原生窗口 PNG 来自同一帧的 renderer final-LDR readback；离屏模式单独记录，不能代替原生窗口测试。

## 应用接入

启用 umbrella crate 的 `terrain` feature；需要保存场景时同时启用 `scene-io`。`AssetServer::load_terrain_async` 仅打开根元数据，随后用 `TerrainInstance::new(handle)` 创建实例并绑定根中各 `material_slot`。本阶段同一页的所有层必须绑定到同一个材质；不同材质会明确报错。

每个 `(Scene, TerrainInstance node)` 配置一个 `TerrainStreamManager`，每帧在渲染前调用 `update(scene, focus_offset_m, fine_radius_m)`。`focus_offset_m` 是实例局部、扣除固定运行原点后的 XZ 米制位置，调用方应先去除普通祖先平移。运行原点以基础 cell 整数地址指定，不改写资产 tile 地址。仅支持平移祖先；任意旋转、缩放和运行中原点迁移留到后续阶段。

`update` 不等待 I/O；保留当前完整 cut，等缺失页读取/解码成功后整体替换。失败由返回值和 `stats().last_error` 报告，可显式 `retry()`；页面损坏不回退成默认地形。销毁仍存活实例的 adapter 前调用 `clear(scene)`，释放页、Geometry 与生成节点。直接删除实例也会清理节点，随后继续调用一次 `update` 释放 adapter 驻留；替换 adapter 的第一次 `update` 会回收前一个 adapter 遗留的生成子树。

完整结果和边界见 [P0–P2 实现与验证](/zh/architecture/terrain-p0-p2-validation)。本阶段的半径选择与 256 页上限是最小原型，不等同于正式大世界 LOD、预算调度和无缝过渡。

## 发布与当前限制

发布先写不可变容器，再读取并检查候选根，最后通过同目录 rename 替换活动根。Windows 容器使用不带覆盖标志的 `MoveFileExW`，其他平台使用不覆盖的 hard link；若同名内容对象已存在，先核对长度，再用固定大小缓冲比较内容，损坏对象会被拒绝而不会覆写。每次成功发布都分配新的 revision；旧容器保留供活动读者和恢复使用，清理是独立操作。测试覆盖容器写入后和根替换前的注入中断，不能据此声称已经模拟所有操作系统的断电持久性。

离线工具仅处理本地依赖；输入 JSON 上限 256 MiB，导入样本数量上限 16 Mi，完整检查最多 65,536 个页坐标，驻留解码 payload 总预算 512 MiB。该预算不等于整个进程峰值，构建/验证还有源快照、临时缓冲和压缩工作区。超出规模需要后续 out-of-core 构建器，不应误认为运行时必须整体常驻。

已发布 source 的根或页面在内存中修改后，必须重新发布，才能把新快照用于构建或来源证明；沿用旧根摘要会被拒绝。当前 cooker 和发布器均拒绝重写包含外部内容引用或扩展的资产，避免生成已失效的未知依赖；已知核心数据与未知可选依赖的纯读取和检查仍允许。植被、水体、编辑器交互与材质过滤仍按[实施计划](/zh/architecture/terrain-roadmap)推进。
