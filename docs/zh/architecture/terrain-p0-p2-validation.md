# 地形 P0–P2 实现与验证记录

记录日期：2026-10-18。状态：**P0–P2 已完成并通过下述验收**。对象：当前工作树中的草案 v0.1 实现。本文记录实际入口与验证边界，不能代替[完整实施计划](/zh/architecture/terrain-roadmap)或作为生产容量承诺。

| 验证层 | 最终结果 |
| --- | --- |
| CPU 格式 / 独立参照 / cooker | 9 + 4 + 8 = 21 项通过；全 targets Clippy `-D warnings` 通过 |
| 真实 Range 与流式生命周期 | 2 项集成测试通过 |
| Scene 地形生命周期 | 3 项通过 |
| Scene IO 地形持久化与真实重新加载 | 5 项通过 |
| 关闭 terrain codec | 2 项通过，明确拒绝地形文档 |
| 原生窗口、普通离屏、高地址离屏 | 各 6 阶段通过，PNG 与统计已检查 |
| editor / 默认 engine 兼容 | editor all-targets、默认 engine + scene-io 检查通过 |
| 文档 | source topology、隔离输出目录 VitePress build 与站点检查通过 |

## P0/P1：CPU 契约与离线构建

新增 `crates/myth_terrain`，不依赖 Scene、renderer、wgpu 或网络层。schema/codec/单页检查与离线完整数据集检查分开，运行时可以只使用单页入口。

| 入口 | 当前能力 |
| --- | --- |
| `schema.rs`、`format.rs`、`payload.rs` | 根描述、能力汇总、容器目录、独立 RAW/ZSTD 页、大小/摘要/编码检查 |
| `cook::import_samples` | 读取真实 JSON 样本的类型化输入，显式量化，允许 W>N 的权重格 |
| `cook::cook` | 由已发布 source 构建嵌套多 LOD 高度、覆盖、权重与误差 |
| `cook::validate_dataset` | 完整跨页/跨层检查；有 source 时另证实源与运行包的逐值对应 |
| `cook::publish` | 内容寻址容器、未变对象复用、候选检查及活动根原子替换 |
| `cook::read_dataset` | 离线完整读取；每次 seek 独立页，不建立整个容器的连续缓冲 |
| `src/bin/myth-terrain.rs` | `fixture`、`import`、`cook`、`check` 原生 CLI |

粗层高度误差使用与基础固定三角剖分嵌套的粗三角面。细/粗高度差在每个基础三角面上是线性的，因此检查其基础顶点可覆盖极值；实现用 i128 有理分子避免巨大整数高度之间的浮点抵消，并把最终非零误差向上舍入。包围范围额外包括未被粗采样选中的峰值。覆盖误差单独来自被省略 MIXED 单元内实体几何的 AABB 对角线，三轴转换与后续归一化计算逐步向上舍入以保持保守性。

完整验证器复用规范算法重建期望的粗数据，逐值检查实际页及其边界；它不是第二套独立算法。测试用手工斜坡、孤立峰值、权重细条和人为损坏提供外部可判定预期，避免仅比较一次编码与一次解码的同源结果。

P0 冻结当前尚未发布的草案契约时，明确 payload 只允许到下一个 8 字节边界的最小零填充（0–7 字节），禁止任意空隙。索引解析同时绑定调用者指定的 Region/overview 与根中该位置的 ContainerRef，再校验摘要、目录和范围；合法但属于其他位置的引用不能替代当前根绑定。这些检查不要求下载完整容器。

P0 独立参照测试 `tests/p0_reference.rs` 使用可手算数据检查：常量平面与解析斜坡跨 LOD 高度精确、几何误差为零；单个基础洞只令各层祖先单元成为 MIXED；一格宽陆地在粗层保守消失；负地址部分页把高度边界夹取与 OUTSIDE 覆盖分开。洞和细条的覆盖误差分别由已知正方形、矩形的对角线直接判定，未调用构建器算法生成期望值。四项测试已通过。

`tests/core.rs` 的九项测试另外覆盖手工编码的高度/覆盖含义、固定三角形查询、W>N 的独立权重格、仅索引加单页读取、重新签名仍非法的目录范围/最小填充、引用绑定、未知必需能力、JSON 歧义、损坏摘要、ZSTD 多帧/尾随字节和解压长度边界。按下述 TEMP/TMP 设置运行 `cargo test -p myth_terrain --target-dir target/terrain-cpu-validation`，已通过这九项核心测试、四项独立参照测试和下述八项构建测试，共 21 项。

## 已执行的 P1 行为验证

命令：

```powershell
New-Item -ItemType Directory -Force D:/myth/output/terrain-p0-p2-20261018/tmp | Out-Null
$env:TEMP = 'D:/myth/output/terrain-p0-p2-20261018/tmp'
$env:TMP = $env:TEMP
cargo test -p myth_terrain --test cook --target-dir target/terrain-cpu-validation
```

本次 Windows sandbox 的默认 AppContainer 临时目录中，原子发布返回 `PermissionDenied`；相同二进制在上述已授权工作目录成功。验证命令只为当前进程及子进程设置 TEMP/TMP，测试仍使用可移植的 `std::env::temp_dir()`。没有放宽不可变对象的禁止覆盖要求。

当前测试 8/8 通过，包含以下行为场景：

1. 负地址 fixture 发布为两个普通 Region 和 overview，三层 LOD 可完整读取；同一 source 和配方重复构建复用相同容器；未被粗样本取到的 1.47 m 峰值仍进入误差上界。
2. 从真实 JSON 数组导入高度与双材质权重；验证正中取偶数的量化，以及位于高度顶点之间的细权重条带。
3. 修改共享边、错误填补 MIXED、减小真实高度误差、移除权重页、替换来源摘要时，完整检查明确拒绝。
4. 正负十亿量级 tile 地址的小数据保持少量页；未采到的 100 m 峰值进入粗层 bounds，伪造较低 bounds 被拒绝。
5. 在容器写入后、根替换前注入失败，活动根字节保持不变且仍可完整打开；重试成功，旧容器仍存在。
6. 启动真正的 CLI 子进程完成 `import → cook → check`，验证单独检查 cooked 和提供 source 时的来源证明标志不同。
7. 已发布 source 的内存页被修改后，即使仍是合法表面，也不能沿用旧来源摘要构建或声称 paired check 成功；重新发布产生新 revision 后才能继续构建。
8. 包含未知可选扩展的资产仍可读取和完整检查，但当前发布器拒绝重写它，原始根字节保持不变。

完整命令与可编辑输入说明见[地形离线工具](/zh/guide/terrain-tools)。测试结果仅说明 CPU 构建、校验和发布行为；不证明渲染、流式调度、帧时间或原生窗口画面。

## P0/P1 当前边界

- 离线工具完整驻留源/产物页，有显式样本、页数及解码字节预算；大型 out-of-core cooker 尚未实现。
- `read_dataset` 是完整检查入口，不可用它替代运行时按需读取。
- 仅提供 JSON 数值样本导入；PNG/EXR/RAW 转换、编辑器笔刷和撤销尚未实现。
- 旧对象不自动回收；真实断电与文件系统耐久性没有通过进程故障注入自动获得证明。
- 当前 source cooker 不理解外部内容/未知扩展的失效规则，因此拒绝重写这些依赖。
- 材质权重仍按 v0.1 精确抽样，不宣称已经提供美术所需的全部远景过滤效果。

## P2：资源、场景与可见加载

| 入口 | 当前能力 |
| --- | --- |
| `myth_resources::TerrainAsset / TerrainHandle` | 只持有不可变根元数据，独立 feature |
| `myth_scene::TerrainInstance` | 稳定 UUID、整数锚点、材质槽和阴影设置；Scene mutation 与生命周期 |
| `myth_assets::terrain::TerrainSource` | 有界根读取、按需索引、独立 payload Range、取消、读取统计 |
| `myth_assets::terrain::TerrainStreamManager` | 初始粗 cut、半径局部细化、完整 cut 替换、细页驱逐、重载与失效处理 |
| Geometry/Mesh 适配 | 局部顶点、固定三角剖分、只画 SOLID、现有 PBR/深度/阴影 |
| renderer geometry cache | CPU Geometry 删除后在帧边界释放缓存引用；无变动 epoch 快跳 |
| Scene IO v9 | URI、预期 revision、材质绑定、稳定实例身份；生成页节点不写回；v1–v8 升级 |
| `examples/terrain_streaming.rs` | 原生交互、六阶段自动路径、离屏路径、PNG 与 JSON 证据 |

运行时没有调用离线 `read_dataset`。加载根只取得元数据，第一次 cut 只读 overview 索引与粗页；进入局部范围后才访问普通 Region 索引和所需页。精细页卸载时同时移除 Scene 生成节点和 CPU Geometry；renderer 在下一帧释放不存在于 AssetStorage 的几何缓存 Buffer 引用，不再等待普通缓存的 6000 帧 TTL。已提交帧仍可保留自己的 Buffer clone，不执行可能破坏在途帧的显式 `destroy()`。

每个 manager 只管理一个 Scene/实例。绑定身份采用资源分配 identity 与根 Arc，而不是 URI 文本；重载同 URI、替换 revision、旧句柄 slot 复用都会失效旧工作。取消或删除实例后返回的任务结果不能重新激活旧页面。`clear(scene)` 是显式销毁入口；直接 Drop 会释放 Geometry，替换 adapter 首次 update 会回收旧生成子树。

## P2 行为验证

以下命令使用前述 TEMP/TMP 设置：

```powershell
cargo test -p myth_assets --features terrain --test terrain_streaming
cargo test -p myth_scene --features terrain --test terrain_lifecycle
cargo test -p myth_scene_io --features terrain --test terrain
cargo test -p myth_scene_io --no-default-features --test terrain
cargo build --example terrain_streaming --features terrain,scene-io
```

assets 的两个集成场景覆盖：

- 用真正的 FileAssetReader 包装允许列表，禁止整文件读取与无关页范围；分别读取普通容器前部、中部、末尾 payload，以及禁止访问精细页时的完整 overview 三个核心 payload。根与两个索引仅产生 3 次读取、0 次 payload 解码；每个目标 payload 独立计数。
- 高地址数据的粗→细→粗、实际页和 Geometry 释放、同 URI 重新分配、adapter Drop/重建的子树回收、在途加载后删除实例，以及仍持有旧句柄的实例遇到资源 slot 复用。旧页不能转移给新资产。

Scene 生命周期检查覆盖 mutation tracking、生成节点被外部重新挂接后的所有者清理，以及阴影设置。Scene IO 分别检查身份/引用/绑定的保存与 fresh load、Save As 重定位、revision 或分配变化的明确拒绝、关闭 codec 时的明确错误。额外真实 cooked 数据端到端场景先加载和驻留页，再保存作者场景，清空旧资源并 fresh load；新 reader 此时只有根读取、0 索引与 payload，随后 update 才重新流式加载，作者快照前后一致。超大 i64 wire 保真检查只证明持久化，不宣称该地址必在当前渲染 profile 内。

## 可复现的窗口与 GPU 证据

工作树基线为 `945a9295480a69a410e88957a07702bda08004df` 加本次 P0–P2 未提交变更。设备：Intel Core i9-9900K、NVIDIA GeForce GTX 1080 Ti；Windows NT 10.0.26200、Vulkan。配置：debug、HighFidelity、GPU-driven Off。原生 winit 实际输出 1600×900，离屏 960×600。本轮不报告 FPS 或帧时间达标结论。

本机证据目录：`D:/myth/output/terrain-p0-p2-20261018/`。其中 `fixture/` 与 `fixture-high/` 是最终源/运行包，`native/`、`headless/`、`headless-high/` 各包含六张图片和 `validation.json`，同名 `.log` 记录 backend/device。初期 `headless-initial/` 只用于调试，不作为最终验收数据。

`evidence-manifest.json` 记录本次变更文件及示例二进制摘要，便于区分未提交工作树快照。代码构建期间出现过 Windows sandbox 无法硬链接增量缓存、自动改用复制的警告；这不影响最终 build/test 退出状态。文档构建输出位于上述隔离目录，没有清理现有 `dist/gallery`。

最终 cooked 根 SHA-256：

| 数据 | SHA-256 |
| --- | --- |
| 普通负地址 | `868e37f2af2e1a021dfd6f47cc67293c6387a5d4a896edc3cd6ead7be7e10be6` |
| 十亿级地址 | `b21cded24d470048a6ab61fe3d11c8b3e5cd7922ea03f4db0b4b170ed8b52c00` |

两套数据均为 2×2 基础 tiles、N=32、W=64、K=1、最大 LOD2；两个普通 Region 加一个 overview，8 个页坐标、24 个核心 payload。高地址版本只平移数据地址，固定运行原点在整数域先相减，局部高度与几何不变。

复现命令见[地形离线工具](/zh/guide/terrain-tools)。已编译示例也可直接执行：

```powershell
$env:RUST_LOG = 'myth_render::core::context=debug'
./target/debug/examples/terrain_streaming.exe D:/myth/output/terrain-p0-p2-20261018/fixture/cooked.myth-terrain --validate --output D:/myth/output/terrain-p0-p2-20261018/native
# 相同命令加 --headless，输出到 headless；换用 fixture-high 则输出到 headless-high。
```

普通 fixture 的窗口/离屏资源序列一致：

| 阶段 | 活跃页 | CPU 解码页字节 | CPU Geometry 字节 | GPU 几何缓存 Buffer 字节 | 累计 I/O 字节 | 累计请求 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| overview | 2 | 27,930 | 75,744 | 76,724 | 3,559 | 8 |
| near-left | 3 | 41,895 | 156,240 | 157,220 | 5,412 | 15 |
| near-right | 3 | 41,895 | 156,360 | 157,340 | 7,479 | 25 |
| four-tile-corner | 4 | 55,860 | 236,856 | 237,836 | 8,204 | 31 |
| far-unloaded | 2 | 27,930 | 75,744 | 76,724 | 8,672 | 37 |
| instance-removed | 0 | 0 | 0 | 980 | 8,672 | 37 |

GPU 字节为当前几何缓存引用的唯一顶点/索引物理 Buffer 大小，包含箱体/蓝色平面的 980 字节；不包含材质、纹理、shadow、在途帧或驱动保留，不能解释为整个进程 VRAM。CPU 页数字不含索引、allocator、暂存/解压工作区或其他资产；删除实例后源元数据与已访问的 3,024 字节索引缓存仍可由 AssetServer 持有。I/O 统计只计成功返回的根/索引/payload 字节。

图像复核检查了普通材质遮挡、箱体投影、孤立峰值、四块公共角及洞下平面；删除实例前后保持同一远处机位，地形消失而参考几何保留。原生 surface 的 BGRA readback 在导出前按声明格式转换为 RGBA；PNG 与像素摘要采用转换后的数据。普通与高地址离屏六个机位的像素 SHA-256 全部相同，证明本夹具在固定原点下的局部绘制保持一致；不外推为动态原点迁移已经完成。

## P2 当前边界与下一步

- 当前是小型可见流式原型，固定运行原点、平移祖先、每 cut 最多 256 页；未实现 P4 的总 CPU/GPU/在途预算、元数据驱逐、多加载源、优先级或设备重建验收。
- 半径与父子递归只承担示例选择；没有几何误差驱动、邻接 LOD 限制、stitch/morph。当前斜坡夹具的公共角检查不能证明任意非共面异 LOD 邻接无缝。
- MIXED 与 OUTSIDE 不画面，粗层洞口可能扩大、细长陆地可消失；保守覆盖语义已验证，正式远景质量仍属 P4。
- 单材质 Mesh/PBR 路径；WGHT 被独立读取和验证，尚未做 P5 权重混合、远景材质过滤或专用地形绘制。
- CPU 文件格式、正常本地文件加载、HighFidelity native/offscreen 已验证；本轮没有验证 WASM、HTTP 服务、BasicForward、压力传送、网络故障或真实断电。
- P3 权威查询/角色碰撞、P4 动态原点迁移、P5–P9 丰富地表和制作流程仍未实现。下一步优先 P3 的一致表面、缺页门控与碰撞覆盖。
