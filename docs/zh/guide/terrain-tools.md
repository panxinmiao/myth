# 地形离线工具

原生 CLI `myth-terrain` 导入样本、构建多 LOD 运行包、检查并发布地形。输入、作者源快照与运行包相互独立。 [地形文件格式](/zh/architecture/terrain-format)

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

## 预览运行包

生成示例资产后，可以用 `terrain_streaming` 查看页面加载和卸载。窗口标题显示驻留页数、CPU 页字节和累计读取量。LOD0 为绿色，LOD1 为土黄色，LOD2 为灰蓝色。转动相机可检查洞口及其下方的平面。

```powershell
cargo run --example terrain_streaming --features terrain -- target/terrain-fixture/cooked.myth-terrain
```

应用接入完整渲染路径时，通过 `AssetServer` 加载 cooked 根并添加 `TerrainInstance`。Renderer 负责页请求与 GPU 驻留。 [地形运行与角色通行](/zh/guide/terrain-runtime)

## 发布与工具限制

发布先写入并检查不可变容器，最后更新根文件。保留仍由旧场景、旧版本或恢复包引用的容器。发布后移动地形时，应一起携带根文件及其依赖。

离线工具处理本地依赖。输入 JSON 上限为 256 MiB，导入样本上限为 16 Mi，完整检查最多处理 65,536 个页坐标，解码 payload 预算为 512 MiB。构建和验证还会分配源快照、临时缓冲和压缩工作区。

修改已发布的作者源后，先发布新的源快照，再构建运行包或校验来源。制作草石树、道路或河流时，应按配方发布关联的内容文件。 [地表内容与应用状态](/zh/guide/terrain-content)
