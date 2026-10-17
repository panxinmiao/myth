# 地形 P3–P5 实现与验证记录

记录日期：2026-10-18。分支：`terrain`。前置提交：`c851ac5e`（P0–P2）。本文记录查询与碰撞、正式流式渲染和四层地表材质的联合里程碑；生产规模能力仍属于 [P9](/zh/architecture/terrain-roadmap)。

运行入口见[地形运行](/zh/guide/terrain-runtime)和[地形材质](/zh/guide/terrain-materials)。文件仍采用未发布的 terrain draft v0.1；Scene IO 升至 v10，以保存世界原点。P0–P2 的历史证据保留在[原验证记录](/zh/architecture/terrain-p0-p2-validation)。

## P3：权威表面与角色通行

`myth_terrain::TerrainQuerySnapshot` 从不可变 LOD0 页按固定三角剖分查询高度、法线、射线及 AABB 内三角面。非共面 cell 不使用双线性高度替代实际三角面；HOLE/OUTSIDE 不产生基础地面。查询质量为 `AuthoritativeLod0`，与 Renderer 当前可见近似的 `VisualLod` 分开。

resources 提供双面 `TriangleMeshCollider`、`TerrainCollisionQuery` 与 `CompositeCollision`。胶囊连续扫掠覆盖面、边和顶点特征；组合查询取最早命中，传播任一 provider 的不可用状态，重叠恢复有迭代与位移上限。三角面是表面，不代表其下方全部空间为实体。

assets 的独立碰撞 manager 只读取 HGHT/COVR，按完整扫掠范围固定 LOD0 页。页 pins、快照、资源分配 identity、revision 与 origin epoch 共同约束查询有效期。可见性和视觉 LOD 不会撤掉角色脚下碰撞。`TerrainWalkSession` 复用现有 `WalkControls`；Pending 保持完整运动状态，失败明确返回 Unavailable。

行为验证使用手工可判定几何、独立凸距离参考及真实文件。它们覆盖非共面插值、负地址/四块角点、孔洞下独立平台、80 组有朝向的胶囊扫掠、缺页、损坏、旧快照，以及完整控制器跨坡面和块边的移动。

## P4：正式渲染、预算与原点事务

`ExtractedTerrainInstance` 和 Renderer 自有驻留状态承接正式路径；作者 Scene 中不生成临时地形 Mesh。地形几何参与同一 prepass、opaque、shadow 与 BasicForward 路径。GPU-driven Auto 可退回支持的直接绘制，Required 明确拒绝。

CPU cut 采用屏幕空间几何/覆盖误差、多加载源、距离滞回和相邻 LOD 差限制。接缝同时约束边界位置、分段拓扑和法线。细化从旧表面过渡到细表面；粗化先将内部起伏降到粗表面，再替换拓扑。一次焦点移动同时引起细化和粗化时，过渡使用新旧 cut 的共同细分，并重新生成邻接接缝，避免旧粗 patch 覆盖大量新细权重页。第二阶段仅替换拓扑，不重复保存已完成的同一材质场。MIXED 不被粗三角面填满，覆盖误差要求近处取得洞口细节。

细长陆地夹具是一条 128 m × 1 m 陆条：单独用粗 LOD2 的保守几何确实没有三角面；P4 取得细页后恢复 128 m² 的实际表面，且不填周围孔洞。这给出了粗覆盖省略细条的可复现限制，而不是把缺失表面解释为无条件连续地面。

读、解码、准备、上传、激活和退役分离；完整新 cut 准备好后才替换旧 cut。取消中的 worker 排空前不无限启动替代读取。页、索引、CPU 几何、在途临时工作区和发布快照参与预算；GPU 统计包含活跃、暂存及等待队列完成的退役几何、纹理和材质。高水位是子系统账本及预留工作区，不是进程 RSS 或整张显卡 VRAM。

CPU／索引／在途上限按 runtime 实例计费，Renderer 汇总 GPU／材质资源；最大实例数也计入仍在排空的取消任务。`max_request_bytes` 与 `read_bytes` 计成功返回的 Range 字节，不含断连前已传输但未成功返回的部分响应，不能作为网卡流量硬上限。冷启动需要完整最粗覆盖及 MIXED 细化闭包；闭包超过页预算会明确失败，当前实现不保证任意规模数据集都能在固定预算下启动。

世界迁移先验证再提交。Scene 处理普通节点层级、相机、灯光、Gaussian、WorldMarker 和运动历史；应用事务处理注册的角色、出生点、插值历史及独立 collider placement。地形顶点在整数地址相减后相对新原点放置。旧碰撞快照和拾取 token 失效，时间历史按新 epoch 重建。Scene IO v10 保存原点和局部坐标；缺省原点（包括 v1–v9）使用零地址／零高度，从实际地形引用推导共同格距，因此旧场景不被强行解释为 1 m 地形。显式原点或多个地形的格距不匹配会在加载时失败。

当前原点 profile 要求共同格距、仅平移的独立地形根节点，以及显式注册的应用坐标持有者。native behavior、动画 mixer/sequence、helper batch 尚无迁移协议，会在修改前拒绝迁移。不能从受支持参与者的验证外推为任意应用私有状态自动兼容。

## P5：稳定层身份与地表外观

WGHT 的采样分辨率独立于高度网格；局部 palette 按稳定 layer ID 映射绑定。导入器规范排序层表，同时重排 layer-major 权重，输入顺序不改变含义。源权重在 cooker 中精确抽样，各样本之和必须为 255。

运行时也独立选择权重 LOD：`material_lod_bias=1` 可在保持几何粗页时请求更细一级 WGHT，不读取对应精细 HGHT/COVR。材质页有独立数量上限，并参与 CPU、在途、过渡 pins 和上传预算。默认 bias 0，更大的 bias 在首版 profile 中明确拒绝。

当前 profile 每页及过渡字段的层 ID 并集最多四层。颜色使用 sRGB 纹理、在线性空间混合；法线与 roughness/metalness 使用线性纹理。源贴图生成有颜色空间和法线语义的 mip，权重保持归一化采样语义。高频权重沿混合 LOD 边缘共享粗页的实际采样，过渡期间旧/新字段使用同一 morph alpha，颜色、法线和 PBR 通道一致。

UV 由整数地址和每层物理周期得到，避免原点迁移后滑动；宏观变化和细节法线距离衰减共享该坐标基础。固定相机 GPU 检查覆盖混合 LOD 边缘、五个过渡阶段、W>N 窄条，以及多个渲染入口的真实 WGSL 模板。支持范围、预算和明确拒绝项以[材质 profile](/zh/guide/terrain-materials)为准。

## 本机验证结果

CPU 为 Intel Core i9-9900K，GPU 为 NVIDIA GeForce GTX 1080 Ti、Vulkan backend，系统为 Windows build 26200，工具链为 Rust/Cargo 1.97.1、`x86_64-pc-windows-msvc`。构建使用 dev/test profile，`debug=0`、`incremental=0`，不作为 release 性能基准。

| 验证层 | 结果 | 正式日志 |
| --- | --- | --- |
| CPU 格式、构建、查询与权重 | 38 通过；Clippy `-D warnings` 通过 | `cpu.log`、`cpu-clippy.log` |
| 胶囊 CCD、地形与组合碰撞 | 10 通过，含 80 组独立距离参考 | `collision.log` |
| 独立碰撞驻留、运行 cut、材质、P2 范围读取 | 20 通过 | `streaming-material.log` |
| Scene 地形生命周期 | 3 通过 | `scene.log` |
| SceneIO 完整测试（terrain + 3dgs） | 132 通过 | `scene-io.log` |
| 关闭 terrain codec | 2 通过 | `scene-io-disabled.log` |
| 实际 WalkControls 与迁移事务 | 4 通过 | `walk.log` |
| 真实 shader 模板 | 16 个变体通过 Naga 检查 | `shader.log` |
| GPU shader／材质／正式渲染行为 | 7 通过，实际创建 GPU device 并回读 | `gpu-behavior.log` |
| 特性与现有入口兼容 | 最小引擎、editor all-targets、P2 示例检查通过 | `engine-minimal.log`、`editor-check.log`、`p2-example-check.log` |

HTTP 夹具使用真实 loopback Range 请求。限速样本为每 10 ms 发送 64 bytes：1,638 bytes 共 26 块，body 实测 255 ms，客户端完成用时 288 ms。故障流程共 98 次容器请求，同时在途峰值 1，取消 2、拒收 stale 2；CPU／在途／索引账本高水位分别为 9,833,264／1,848／16,416 bytes。相同 URI 更新后，revision 确实变化，指定采样高度从 11.41 m 变为 35.41 m；旧响应排空期间的每次新 cut 都检查 revision 与实际高度。这些数字是该小夹具的结果，不代表生产数据集吞吐率。

额外的联合夹具使用 N=32、W=64、maxLOD=3 和 material bias=1，往返移动焦点以同时触发细化和粗化。每个发布 cut、共同细分过渡和最终阶段都实际编译完整权重 atlas 与 PBR 材质；暂态最多 25 个 patch、每 patch 最多 30 个源页，未提高 32 源页上限。逐三角形检查覆盖面积和孔洞，逐共享边段检查两端高度及法线；不以页数变化代替表面正确性。

GPU 组合验证包括 HF／Basic 的真实地形、普通 Mesh、相机和灯光；HF 还包含 Gaussian 与 TAA。128×128 迁移前后回读的 RGBA 平均通道误差为 HF 0.023758／255、Basic 0.022171／255；分别有 19／65,536 个通道的差值超过 8，差异集中在阴影边缘。独立 velocity 回读验证普通 Mesh 与地形不产生原点迁移假速度。256 KiB／帧上传约束下，101 次 focus 变化仍保持完整可见 cut；细节峰值从 2.36 m 连续降至 0.89 m 再回到 2.36 m，逐帧高度变化小于 0.12 m。重建 renderer/device 后原 Scene/Assets 可重新显示，旧生成资源被释放。

材质 GPU 检查实际读取共享 shader，覆盖颜色、完整 RGB 法线、roughness／metalness、五个 morph 阶段、W>N 窄条和独立权重 LOD。合法 LOD0／1／2 交汇夹具比较两条共享边，并沿影响相等的对角线采样，验证连续多邻页混合不会硬切换材料来源。

## 固定场景与实际窗口

`terrain_world` 使用 8×8 个 N=32 tiles，范围为 256 m × 256 m，W=64、四层 PBR、半米权重格和一个 8 m × 8 m 洞口。棋盘层纹理用于观察尺度、接缝和 UV 稳定性。普通 Mesh、独立平台、光照、角色与地形同时存在；Scene 中始终只有三个作者 Mesh，地形绘制资源属于 Renderer。

四组配置各完成八个阶段，共保留 32 张 PNG；每张图的原始 RGBA 摘要均与运行记录核对。

| 配置 | 分辨率 | 迁移前后平均 RGBA 通道差（0–255） | 最大差 |
| --- | --- | --- | --- |
| HF 离屏 | 960×600 | 0.000225694 | 1 |
| BasicForward 离屏 | 960×600 | 0.000232205 | 1 |
| 高地址 HF 离屏 | 960×600 | 0.000225694 | 1 |
| HF 原生窗口自动运行 | 1600×900 | 0.000245486 | 1 |

四组的可见页数轨迹一致：overview **4** → 近景 **19** → 混合 LOD **16** → 四块交点行走 **28** → 迁移前 **25** → 迁移后 **25** → 远景 **4** → 删除实例 **0**。行走均完成 330 个 Ready 控制器步；共同细分过渡结束后才记录阶段帧。删除实例后的活跃、暂存、退役几何与纹理、生成材质、材质 CPU 缓冲及排空任务全部归零。

四组的 GPU 账本高水位均为 26,467,232 bytes，CPU cut 与预留工作区高水位为 29,729,076 bytes。迁移前后成功 Range 读取量保持不变：普通地址三组均为 342,450 bytes，高地址为 342,740 bytes。当前迁移会重新评估需求和材质过渡，不承诺零 GPU 准备工作。

高地址初始原点为 `[-32000000128, 31999999872]` 个 base cells；与普通地址的八张对应画面逐 RGBA 字节一致。该检查验证相同小区域放到巨大整数地址后的行为，没有生成地址之间的完整世界，不能替代 P9 的大数据集驻留验证。

## 复现与证据边界

```powershell
./scripts/validate-terrain.ps1 -Gpu -Native `
  -OutputDirectory D:/myth/output/terrain-p3-p5-20261018 `
  -TargetDirectory E:/3dgs/output/myth-terrain-p3-p5-target
```

脚本仅为当前进程设置 TEMP/TMP、Cargo target 和 debug 配置，结束后恢复；每组测试保留独立日志。`terrain_world` 创建并保留 source/cooked 数据，以八个阶段记录近中远景、四块交点通行、原点迁移、远离后的卸载与实例删除，输出 PNG 和 JSON 账本。

修改过的 Rust 文件通过 rustfmt 检查，Git diff 检查通过；文档构建使用独立 `docs-site` 输出目录，并通过站点检查，不覆盖已有 gallery 构建内容。

证据根目录为 `D:/myth/output/terrain-p3-p5-20261018`。正式证据以本页表格指定的日志和 `hf`、`basic`、`high-address`、`native` 四个目录为准；带 `initial` 或 `audit` 名称的是保留的排查记录。`environment.json`、`source-snapshot.json` 和 `evidence-summary.json` 记录环境、验证时源码摘要、逐帧像素比较、运行二进制及 source/cooked 资产摘要。

本机 Windows 默认 sandbox 临时目录不支持本工具使用的不可变发布操作，故 TEMP/TMP 指向验证目录；本地 HTTP 故障测试也需允许 loopback TCP。D 盘构建缓存曾占满磁盘，旧 `target/debug/incremental` 已保留迁至 `E:/3dgs/output/myth-engine-cache-relocation-20261018/incremental`，本里程碑后续构建全部使用上述 E 盘 target，没有删除其他历史验证目录。

本轮不声明 WASM、任意驱动/device-loss 恢复、所有平台的逐位确定性或生产世界规模性能。资源重建测试与真正的设备丢失不同；自动运行原生窗口与人工连续游玩验收不同。P6 的草石树、持久交互状态以及 P7–P9 的编辑与生产工作仍待后续实施。
