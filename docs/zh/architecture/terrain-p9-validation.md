# 地形 P9 生产规模验证记录

记录日期：2026-10-18。分支：`terrain`。前置提交：`7e5c4f3d`（P6–P8）。配套：[实施计划](/zh/architecture/terrain-roadmap) · [P6–P8 记录](/zh/architecture/terrain-p6-p8-validation)。

本记录区分格式与资产验证、局部制作流程、运行时预算、GPU 性能和画面验收。生产规模的结论以本次实际完成的设备、配置、数据集和运行证据为准；没有执行的组合不由小场景或历史结果代替。

## HF 重载性能异常的定位

P6–P8 的 debug 短窗口曾记录约 1.1 ms 到 6 ms 的 GPU 时间变化。复查逐帧记录后，变化发生在卸载之前；Shadow、Transparent、ToneMap 等多个 pass 同时变慢，重载前后可见对象、LOD 和驻留量没有相应增长。新增 `--stationary` 模式保持同一镜头和内容，不执行采集、卸载或重载，也能复现变化。

同机 `nvidia-smi` 每 100 ms 只读采样给出了直接关联：静止场景在 P0 / 1442 MHz 核心 / 5508 MHz 显存时的 GPU 中位数为 1.156 ms（99 个匹配样本），降为 P5 / 746 MHz / 810 MHz 后为 5.903 ms（612 个匹配样本）。这是自适应电源状态影响短基准窗口，不能归因于重载后的地形资源泄漏。

`terrain_ecosystem` 增加按阶段的墙钟预热、可配置采样帧数和帧间等待、静止诊断、样本观测时间及构建模式。`scripts/analyze-terrain-clocks.py` 对照同机时间戳，排除电源状态切换边界。正式复测采用 release、每阶段稳定后预热 12 秒、160 帧窗口丢弃前 40 帧、无人工 sleep：

| 相同场景阶段 | GPU p50 / p95 | 设备状态 |
| --- | --- | --- |
| 采集后、卸载前 | 1.149 / 1.419 ms | P0，1632 / 5508 MHz，81 样本 |
| 卸载后返回 | 1.170 / 1.397 ms | P0，1569 / 5508 MHz，82 样本 |

重载后核心频率降低约 3.86%，GPU 中位数增加约 1.87%；本轮没有足够的相同频率配对样本，因此不宣称逐频率完全一致。原先约五倍的退化已消失。没有修改系统 GPU 功率策略或锁频，也没有为未证实的渲染器缺陷添加优化。此处修正的是性能验收方法；新增真实材质共享优化另见下文。

重载前后固定帧逐像素一致（RGBA mean/max 均为 0），采集后保留的 569 个部件实例身份一致；迁移原点前后 RGBA 平均差为 0.0866/255，最大差 176 出现在少量边缘像素，并非逐像素相等。卸载及移除后绘制与阴影实例均归零。

诊断证据：`D:/myth/output/terrain-p9-20261018/hf-stationary`、`hf-stationary.csv`。最终复测：`E:/3dgs/output/myth-terrain-p9-20261018/p9-final-supported/ecosystem-hf` 及同级 `ecosystem-hf-nvidia.csv`。`clock-analysis.json` 保存完整匹配结果。停止只读采集时留下最后一条不完整 CSV 行，分析器只跳过该尾行并记录 `truncated_tail_rows=1`；前后阶段完整样本均匹配，内部不完整行仍拒绝，原始 CSV 未修改。时钟采样按 CPU 观测时间匹配，异步 GPU 回读有短暂滞后，不是每条 GPU 指令执行时的精确频率轨迹。

## 本次设备与真实数据量

本机为 i9-9900K（16 逻辑线程）、GTX 1080 Ti 11 GiB、驱动 581.57、Windows build 26200、Rust 1.97.1。运行数据放在 E 盘；性能基线使用 release，GPU 后端和实际分辨率由运行报告记录。

以下三档均已完成逐页编码回环和全部磁盘 payload 读回校验，根文件在验证完成后发布。64 km 档共有 87,381 个不同的高度 payload SHA，运行容器 4,097 个：

| 范围 | 运行 payload 坐标数 | 压缩 payload bytes | 格式解压 bytes | 根 JSON bytes | 全部容器索引 bytes |
| --- | ---: | ---: | ---: | ---: | ---: |
| 2,048 m | 85 | 5,530,082 | 12,715,235 | 2,701 | 30,840 |
| 16,384 m | 5,461 | 356,149,890 | 816,916,451 | 74,911 | 1,978,296 |
| 65,536 m | 87,381 | 5,699,532,556 | 13,071,411,171 | 1,182,756 | 31,653,816 |

64 km 档的 Source 容器另占 4,088,618,968 bytes；生成及全读回验证耗时 538.4 秒。该耗时包含磁盘读取、认证、解压及重复根验证，并非单独的 cooker 吞吐基准。

## 固定运行 profile

三档使用同一上限：128 页、CPU 1,536 MiB、CPU 几何 384 MiB、GPU 几何 1,024 MiB、GPU 地表纹理 64 MiB、容器索引缓存 16 MiB、在途 8 MiB。近处加载半径 224 m、滞回 256 m，单 ground 层，无地表内容 sidecar，无方向光阴影。相机位于路径点上方 200 m、Z 方向偏移 70 m，朝向该路径点；三档可见范围、光照和局部地形一致。相机前向另作实际方向检查，避免近乎垂直的 look-at 被 Transform 拒绝后仍继续计量。

此 N=256 规模 profile 使用原子 LOD 切换（`morph_duration_s=0`）。最初 768 MiB、平滑两阶段切换的配置在跨区时被明确拒绝：旧 cut、新 cut、共同细分网格及临时向量不能同时容纳。没有把提高预算或关闭 morph 描述成算法优化；P4 平滑过渡继续由其专门回归验证，本记录不据此承诺 64 km 平滑 morph 在上述内存配置可用。

正确相机下的第一轮 64 km 运行还在 67→76 页切换时触发 1,536 MiB CPU 上限。这次有可消除的实际浪费：原子切换仍为所有顶点采样旧表面并分配 morph endpoints，最后因 morph 关闭而丢弃。修复后原子路径完全跳过这些计算和分配，也不保留未使用的上一组权重页。

网格构建同时改为按接缝最坏容量预留位置、UV、索引和 midpoint；共享法线用已知容量的排序向量累加，保持原全局整数 key 和三角遍历顺序。工作区预算取“法线累加阶段”和“Geometry 拷贝阶段”的真实共存向量上界，并计入逐页 lookup、边界体积计算的位置副本、morph mask 和发布后 Vec 剩余容量。没有简单降低原来的系数来绕过检查。76 页构建的 bulk 预留由约 1.22 GB 降至约 0.65 GB，旧 cut 和新解码页仍另计；固定运行预算保持不变。独立审查检查了公式、接缝拓扑与法线累加语义，实际低预算细分/粗化回归另验证旧覆盖保留及完成后的无 morph 状态。

全域 overview 仍保持 2:1 层级覆盖。世界从 2 km 扩大到 64 km，远处粗页数量会随 LOD 树深增加；固定预算不等于实际驻留严格常量。中世界全部 CPU payload 元素展开约 3.026 GiB，大世界约 48.4 GiB，分别超过本 profile 预算约 2.06 与 33 倍。这里不包含全世界几何，也不等同于操作系统内存统计。

探针将原始帧流写入 `frames.jsonl`，不在应用中累积全部 JSON。GPU 每三帧完成一次队列等待，避免空场景无节流提交数千帧、使 GPU 时间落到错误阶段；等待单独记录，不加到 CPU update/render 时间。正式稳态窗口在驻留稳定后再等待 12 秒，原始加载和预热帧仍保留。快速往返只执行固定 90 帧，角色实际推进固定 480 步，等待截图不继续改变路径。

规模探针每阶段预热后保留 240 帧，前 20 帧和截图请求帧不进入稳态统计。回压后 API 只提供最近一次 GPU 结果，通常每三帧获得一个样本，不代表全部提交帧；正式检查要求每个非 churn 阶段至少 60 个稳态 GPU 样本、零回读错误和零无法关联的帧。生态探针使用 160 帧、丢弃前 40 帧，两者窗口不同。CPU update/render 不包含日志序列化和显式 GPU 等待，完整帧间隔另列。GPU 计时按实际 renderer frame 关联到提交阶段，不按回读到达阶段归类。

## 正式规模矩阵结果

最终源码的 schema 3 矩阵已完成，`run-manifest.json` 状态为 `passed`。证据根目录为 `E:/3dgs/output/myth-terrain-p9-20261018/p9-final-supported/`：五组正式运行合计 423,320 帧，各自保存 `validation.json`、`frames.jsonl`、九阶段 PNG 和同级 NVIDIA 只读时钟采样；聚合数据在 `analysis/analysis.json` 与 `analysis/analysis.md`。另有中央与末端两条扩展工作流共 31,587 帧，汇总在 `extended-route-analysis/`。下表全部使用这轮最终数据；修复前的 `p9-verified/` 和失败运行仅作为历史排查证据保留。

三档 HF 与 16 km BasicForward 使用 960×600 离屏输出；16 km 原生窗口实际为 1200×750。CPU/GPU 配置、测量窗口和缓存语义采用上节固定 profile。通过含义为该设备、内容配置和实际路径下的流送、预算及证据门槛通过，不代表每帧都低于 16.667 ms，也不代表人工美术或用户验收已经完成。

### 驻留与退役高水位

| 运行 | 实际分辨率 | 初始→远端活动页 | CPU工作集峰 MiB | CPU保留cut峰 MiB | GPU计入峰 MiB | GPU退役几何峰 MiB | 索引峰 KiB | 在途峰 KiB |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| scale-8-hf | 960×600 | 22→25 | 359.3 | 263.7 | 166.6 | 88.0 | 32.0 | 90.7 |
| scale-64-hf | 960×600 | 49→58 | 832.0 | 600.6 | 379.4 | 204.2 | 158.4 | 97.8 |
| scale-256-hf | 960×600 | 67→76 | 1039.3 | 802.7 | 507.1 | 267.5 | 638.4 | 479.9 |
| scale-64-basic | 960×600 | 49→58 | 832.0 | 600.6 | 379.4 | 204.2 | 158.4 | 97.8 |
| scale-64-native | 1200×750 | 49→58 | 781.5 | 600.6 | 379.4 | 204.2 | 158.4 | 97.8 |

这些是引擎明确计账类别，不是进程 RSS 或整卡显存；CPU 保留 cut 已参与工作集预算，不可再次相加。GPU 总计入包含同时存在的 active/staged/retired 几何、纹理和材质。三档固定预算下活动页随全域 overview 树深增长，不能写成严格恒定驻留。所有运行卸载与 owner 移除后生成的 GPU 几何/地表纹理均归零。

### I/O、解码与取消

| 运行 | 应用收到 MiB | 唯一payload MiB | 总读/payload | payload/唯一payload | 解码累计 ms | 读等待累计 ms | 取消/stale最大计数 | read_errors |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| scale-8-hf | 4.19 | 2.05 | 1.008 | 2.033 | 115.358 | 46.039 | 3/3 | 1 |
| scale-64-hf | 10.80 | 5.41 | 1.020 | 1.956 | 233.031 | 97.276 | 6/6 | 2 |
| scale-256-hf | 16.97 | 7.51 | 1.112 | 2.031 | 323.086 | 157.255 | 45/45 | 11 |
| scale-64-basic | 10.86 | 5.41 | 1.020 | 1.967 | 248.379 | 98.461 | 30/30 | 3 |
| scale-64-native | 27.35 | 5.41 | 1.008 | 5.016 | 644.310 | 260.071 | 45/45 | 37 |

全部 read-event trace 完整、无 payload 解码失败，warm-resident 新增读取和上传均为 0。`read_errors` 是 AssetReader 未成功返回的尝试数，包含取消返回；它不是磁盘损坏计数，当前聚合也不细分错误原因。运行时没有最终准备错误或 stale cut 激活。

总读/payload 体现根与索引元数据开销；重复 payload 放大包含卸载重载和快速往返取消。Native 的 90 帧往返实际墙钟更长，取消/读量更高，不能与 headless 解释成相同时间调度。这里是 AssetReader 已返回的字节，不是物理磁盘 I/O；后台等待/解码累计不等于主线程耗时。OS 缓存未清空。

### 稳态时间（p50 / p95，ms）

| 运行 | 阶段 | CPU update/render wall | GPU | GPU样本数 |
| --- | --- | --- | --- | --- |
| scale-8-hf | warm-resident | 0.249 / 0.425 | 2.438 / 2.680 | 74 |
| scale-8-hf | warm-cache-reload | 0.316 / 0.521 | 2.426 / 2.457 | 73 |
| scale-64-hf | warm-resident | 0.319 / 0.482 | 2.433 / 2.456 | 73 |
| scale-64-hf | warm-cache-reload | 0.349 / 0.567 | 2.440 / 2.794 | 73 |
| scale-256-hf | warm-resident | 0.326 / 0.525 | 2.442 / 2.770 | 73 |
| scale-256-hf | warm-cache-reload | 0.400 / 0.594 | 2.442 / 2.804 | 73 |
| scale-64-basic | warm-resident | 0.295 / 0.525 | 2.346 / 2.734 | 73 |
| scale-64-basic | warm-cache-reload | 0.277 / 0.441 | 2.340 / 2.549 | 73 |
| scale-64-native | warm-resident | 16.127 / 16.490 | 4.251 / 4.375 | 147 |
| scale-64-native | warm-cache-reload | 15.960 / 16.359 | 4.173 / 4.249 | 146 |

CPU update/render 排除了 JSON 记录、PNG 保存、显式 GPU 队列等待与人工 sleep，但 native 的 render 调用可能包含 swapchain acquire/present 等待；native 约 16 ms 的 CPU wall 不能解释成 CPU 计算开销，也不能与离屏约 0.3 ms 直接比较。Native 实际 1200×750（系统 DPI），headless 960×600，GPU 数字也不是同分辨率对比。全部八个非 churn 阶段均满足至少 60 个稳态 GPU 样本，实际最低 73；map_errors=0、unmatched=0、样本最大滞后 2 帧。

### 完整帧间隔（包括证据记录、显式队列等待及 native 呈现）

| 运行 | 阶段 | interval p50 / p95 / p99 ms | interval最大 ms | 显式GPU等待最大 ms |
| --- | --- | --- | --- | --- |
| scale-8-hf | warm-resident | 0.543 / 7.460 / 7.572 | 16.270 | 7.584 |
| scale-8-hf | warm-cache-reload | 0.738 / 7.279 / 7.508 | 19.904 | 19.358 |
| scale-64-hf | warm-resident | 0.699 / 7.325 / 7.505 | 16.175 | 7.124 |
| scale-64-hf | warm-cache-reload | 0.877 / 7.100 / 7.334 | 58.582 | 57.706 |
| scale-256-hf | warm-resident | 0.768 / 7.278 / 7.457 | 15.800 | 7.199 |
| scale-256-hf | warm-cache-reload | 0.850 / 7.139 / 7.410 | 60.639 | 59.873 |
| scale-64-basic | warm-resident | 0.649 / 7.149 / 7.325 | 16.124 | 7.500 |
| scale-64-basic | warm-cache-reload | 0.774 / 6.864 / 7.135 | 56.814 | 55.705 |
| scale-64-native | warm-resident | 16.668 / 21.195 / 21.336 | 34.378 | 4.680 |
| scale-64-native | warm-cache-reload | 16.686 / 21.036 / 21.327 | 91.431 | 62.069 |

interval 表使用该阶段的完整记录（包含加载与预热），不是上表末尾 220 个稳态 CPU 帧；两种分位数不能混淆。每三帧集中 GPU 等待使离屏 interval 出现约 0.5–0.9 ms 与 7 ms 的分组，不能用 interval p50 倒数声称 FPS。Native 重载阶段完整 interval 最大 91.431 ms，仍存在可见卡顿风险。

### 长帧与同帧事件

阈值为 16.667 ms。GPU 长帧数量只统计被观测的 GPU 样本。关联事件提供排查线索，不表示因果已经确定。

| 运行 | CPU长帧/GPU长样本 | CPU最大 ms及阶段 | 同帧事件 | GPU最大 ms及阶段 | 完整interval最大 ms |
| --- | --- | --- | --- | --- | --- |
| scale-8-hf | 0/0 | 15.780 / route-distant | CPU未达长帧阈值 | 6.879 / warm-cache-reload | 19.904 (warm-cache-reload) |
| scale-64-hf | 6/4 | 29.707 / route-distant | upload，读0.00 MiB/传7.08 MiB | 19.909 / warm-cache-reload | 58.582 (warm-cache-reload) |
| scale-256-hf | 7/2 | 42.380 / churn-recovered | upload，读0.00 MiB/传10.61 MiB | 20.445 / warm-cache-reload | 60.639 (warm-cache-reload) |
| scale-64-basic | 5/3 | 27.967 / churn-recovered | upload，读0.00 MiB/传3.54 MiB | 18.980 / warm-cache-reload | 56.814 (warm-cache-reload) |
| scale-64-native | 139/2 | 28.680 / warm-cache-reload | read，读2.11 MiB/传0.00 MiB | 31.117 / warm-cache-reload | 91.431 (warm-cache-reload) |

16/64 km HF 的 CPU 峰值分别伴随 7.08/10.61 MiB 上传；Basic 本轮峰值 27.967 ms 伴随 3.54 MiB 上传。16/64 km HF 重载早期 GPU 峰值 19.909/20.445 ms 分别与读取 1.94/1.91 MiB 同帧；这些是加载及预热期间的瞬态，稳态未持续退化。2 km 本轮没有超过阈值的 CPU 帧或已观测 GPU 样本。

历史 schema 2 的 Basic 冷启动曾出现 351.962 ms CPU 峰值，RDG FinalizeDrawPlans 阶段最大 346.695 ms，伴 10.61 MiB 上传；保留在 `p9-verified/`，不混入本轮分位数。本轮未复现该峰值，仍不能据此保证首次驱动/管线缓存状态下的延迟；“冷运行时”只说明新建 renderer/runtime，未清空 OS 或驱动缓存。

### 覆盖、碰撞与像素证据

| 运行 | 发布cut检查数 | 总Pending帧 | clear后真实Pending帧 | 推进步数 | 恢复/性能gate |
| --- | --- | --- | --- | --- | --- |
| scale-8-hf | 6 | 8 | 5 | 480 | 通过/通过 |
| scale-64-hf | 6 | 8 | 5 | 480 | 通过/通过 |
| scale-256-hf | 6 | 8 | 5 | 480 | 通过/通过 |
| scale-64-basic | 6 | 8 | 5 | 480 | 通过/通过 |
| scale-64-native | 6 | 3 | 2 | 480 | 通过/通过 |

五组均为 schema 3，每次实际发布的 cut 都验证根范围完整覆盖、无重叠和 2:1；稳态相机与目标位置实际处于 LOD0，跨块行走阶段的角色位置同样为 LOD0。正式起点路径的预算受限细化计数均为 0。快速往返期间允许继续显示完整旧 cut，待目标切分完成后恢复局部细节；不将中间帧的较粗覆盖冒充已达到目标细节。

三档 HF 的 cold-runtime、warm-resident、cross-tile-walk、route-distant、warm-cache-reload 共 10 对跨规模比较：RGB 平均绝对误差=0，最大通道误差=0。Basic/native 因路径/分辨率不同不混入此比较。相机方向已在运行中验证，所有固定帧均保存在最终目录；此像素证据不替代人工自由漫游验收。

### 64 km 中央与末端的独立工作流

起点比较路径位于 768↔1280 m，相机 Z 再偏移 70 m。中央与末端分别使用 `--route-offset-m 32768` 和 `--route-offset-m 63488`，偏移同时作用于 X/Z、初始控制器与角色出生点；偏移必须为 256 m tile 整数倍，完整路径与滞回范围须处于根范围内。两条路径均以同一最终源码、同一预算完成九阶段 `--warmup-ms 0` 工作流。

| 偏移 m | 帧数 | 初始→远端活动页 | CPU峰 MiB | 活动几何峰 MiB | GPU总计入峰 MiB | 索引峰 KiB | 细化受限计数 | clear后Pending |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 32768 | 18243 | 103→103 | 1476.8 | 362.8 | 731.0 | 670.0 | 1 | 4 |
| 63488 | 13344 | 76→79 | 1115.9 | 278.1 | 549.6 | 606.8 | 0 | 3 |

中央相机/目标实际访问 tile 131→133，末端访问 tile 251→253；两者均保持局部 LOD0，跨 tile 行走完成 480 步，清空后恢复，卸载与移除后 GPU 归零。每条路径均有 6 次已发布 cut 的完整覆盖/无重叠/2:1 检查，取消/stale 均为 45/45，GPU 回读错误和无法关联样本均为 0。中央显式拒绝 1 项外围细化以守住预算；末端细化受限计数为 0。远处原始孔洞在两条路径均以精确对齐的 LOD4 保留。

中央/末端应用收到 21.65/16.21 MiB，总读/payload 为 1.088/1.116，payload/唯一payload 均约 2.018；读取 trace 完整，无 payload 解码失败。中央 CPU 最大 52.747 ms 伴 10.62 MiB 上传，末端最大 40.340 ms 伴 14.20 MiB 上传；短流程仍有上传长帧。由于未做 12 秒稳态预热，两条报告明确标记 `performance_verified=false`，不与正式性能表混合，也不跨不同偏移做逐像素等同比较。

证据分别位于 `p9-final-supported/scale-256-offset-32768-workflow/` 与 `scale-256-offset-63488-workflow/`，聚合在同目录 `extended-route-analysis/`。这些验证覆盖了起点、中央和末端的实际访问路径，不代表对 64 km 根中每个位置、任意多 focus 或任意内容密度作了穷举验收。

### 预算选择修复及历史失败

中央首次补测的目标切分约 113 页，在 CPU 几何 384 MiB 上限下返回 `terrain tessellation exceeds geometry budget`，仍保留最初 13 张粗页。失败日志为 `D:/myth/output/terrain-p9-20261018/offset-32768.log`；不能用起点矩阵通过代替这项缺口。修复前末端 schema 2 和中间中央短流程证据继续保留，但最终结论使用上面的最终 schema 3 结果。

此前选择器先按距离和误差完成细化，再由构建阶段检查几何预算；中心四向层级闭包超过预算时，即使完整的较粗覆盖可以容纳，也会直接失败。新选择器先构建孔洞等强制覆盖及其 2:1 闭包，再按 focus 优先级、误差/距离紧迫程度和距离逐个尝试可选细化。每次尝试把全部子页和接缝平衡闭包作为一个事务，使用与实际 tessellation 相同的接缝容量上界检查页数、几何、解码工作区、独立材质页及 CPU 预算；不满足时保留完整父页，并通过 `budget_limited_refinements` 明示目标细节有所降低。

仍被引用的旧 cut 在 worker 启动前扣除，平滑过渡还检查共同细分及两阶段共存上界。强制覆盖不能容纳时仍明确失败并保留旧 cut，不能通过抹去孔洞换取通过。新增回归分别以几何和 CPU 预算触发降级，检查旧/新 cut 共存、完整覆盖、2:1、接缝，以及孔洞必须保留。预算上限没有调整。

schema 3 从 renderer 的实际已发布 cut 取得坐标。远处夹具孔洞 `[784,800)²` 允许 LOD0–4，但要求 `2^LOD` 整除 784、800 和 16，使边界恰落在 coverage 格点上。最初探针把远处孔洞也强制为 LOD0，错误拒绝了可精确表达空洞的 LOD4；该探针假设已修正，相机、目标及行走细节门槛没有放宽。这里的孔洞证据是夹具解析定义与格点约束，不是新增 GPU 像素拾取结果。

## 原计划验收矩阵

| 输入 | 几何配置 | 验证目的 |
| --- | --- | --- |
| 接缝/拓扑 | 2×2 tiles，多个 LOD、孔洞与细长地形 | 沿用实际回归入口复验边界和统一查询表面 |
| 小世界 | 8×8 tiles，N=256，1 m 间距，2,048×2,048 m | 同预算基线、完整工作流 |
| 中世界 | 64×64 tiles，N=256，1 m 间距，16,384×16,384 m | 完整页集合显著超出固定 CPU 驻留预算 |
| 大世界 | 256×256 tiles，N=256，1 m 间距，65,536×65,536 m | 根索引增长、按需读取、固定可见区和资源释放 |
| 高地址 | 正负大整数 tile 地址的局部数据 | 整数寻址、原点迁移和持久身份 |
| 写实示例 | 独立场景和固定相机 | 材质、内容密度、阴影、水面与整体视觉效果 |

运行场景需记录逐帧时间及长帧关联、冷/热缓存语义、CPU/GPU/在途与退役资源、索引、I/O 和解码/上传、取消/stale、LOD 覆盖、碰撞缺页与恢复。写实示例的可见效果与规模探针的固定配置分别验收。

## 规模夹具及格式证明

新增 `myth-terrain-scale` 是专用验证数据生成器。它绕过全世界 `Dataset` 驻留，使用现有公开 payload codec，逐页采样、压缩和写出真实 Source 与 Cooked 容器。每个 worker 仅持有当前页 scratch，完成目录通过有界 channel 传给主线程；根引用、目录和已见高度摘要随索引规模增长。生成器不是通用导入器或现有编辑器的容量扩展。

三档世界固定 `N=256`、`W=32`、间距 1 m、`region_lod=2`、`max_lod=log2(side)`、seed、dataset/grid 身份和单一 `ground` 材质槽。全局范围从 tile `(0,0)` 起。固定局部坐标在三档中保持相同高度、覆盖和材质；世界扩展不改变原有区域。

高度采用全局整数坐标函数：两个三角波的整数取整之和，加 0–15 tick 的坐标散列噪声，量化单位为 1/64 m。实际源高度范围为 0–1295 tick。每个 Cooked 高度 payload 的 SHA-256 必须唯一；Source 与 Cooked 的 LOD0 使用同一次编码结果，但分别写入各自真实文件，不用复制同一个小世界文件伪装世界规模。有限孔洞为全局半开区域 `[784,800)×[784,800)` base cells；覆盖按整数范围交集精确归约。

高 LOD 页仍有完整的高度、coverage 和权重 payload。高度误差上界有独立解析依据：最大采样步长 256，三角波折点均与每级粗格边界对齐；未取整的两个三角波在每个粗 cell 内是仿射面。取整项相对该面的误差位于 `(-2,0]` tick，噪声位于 `[0,15]` tick，因此细、粗三角面都位于同一仿射面加 `(-2,15]` tick 区间，误差小于 17 tick，即 0.265625 m。LOD0 误差为零。MIXED 覆盖误差采用严格大于被省略实体 cell 的三维 AABB 对角线的安全上界。精确公式、seed、常量和配方摘要保存在 `recipe.json`。

生成时每个压缩页均通过生产解码器回环比较；完成后重新读取每个真实容器索引及全部 payload，验证实际磁盘 offset、长度、ZSTD 帧、SHA-256、数据布局和 metadata。全部验证完成后才发布 Source/Cooked 根。Cooked 的 `source_root_sha256` 指向真实 Source 根字节，`recipe_sha256` 指向实际配方。完整验证不调用受离线内存限制的 `read_dataset` 全世界加载路径。

`fixture-report.json` 分别记录以下字节口径，不能互相替代：

- `stored_payload_bytes`：实际独立压缩 payload 总和。
- `decoded_payload_bytes`：文件解压后的紧凑布局，包括 u16/u32 高度和 packed coverage。
- `runtime_decoded_page_bytes_all_lods`：CPU 页的 Vec 元素存储下界，包括 i64 高度、逐 cell coverage、palette 和权重，不含对象及分配器开销。
- `container_bytes` 和 `index_bytes`：文件完整长度及认证索引大小；前者还含对齐字节。

本夹具每个完整页坐标的 CPU payload 元素为 `257²×8 + 256² + 33² + 4 = 595,021` bytes。即使中世界压缩文件可以小于某项驻留上限，全部页的 CPU 展开量仍应与实际 CPU 预算单独比较。不能用压缩比推导运行时驻留能力。早期生成报告未包含该新增字段时，可用已验证的 `page_coordinates×595,021` 精确补算，资产字节无需重建。

## 有界局部制作流程

`myth-terrain-scale edit` 从实际生产 Source 包中按范围读取 tile `[2,4)×[2,4)`：4 个 LOD0 tile、12 个 payload，形成 512×512 m 的可编辑工作区。它核对原始共享边，将实际样本交给现有 `TerrainEditSnapshot` 和 `TerrainEditSession`，执行以下流程：

1. 导入局部源并构建基线候选。
2. 在全局 `(768,768)` 四 tile 公共角抬高，撤销和重做，并构建共享边一致的候选。
3. 在一个 tile 内再次编辑，验证真实增量执行只重建该 tile 和其父页，复用其他三张 base 页。
4. 保存后从完整恢复快照创建新会话，重新构建并比较全部实际 payload 和 metadata。
5. 发布独立的 `edited.myth-terrain`，从磁盘重新读取 Source/Cooked 并执行源对应验证。

`local-edit-report.json` 记录读取字节、页数、快照大小、实际重建/复用数、恢复一致性及重新加载结果。此流程产生独立的局部资产，未将修改合并回整张大世界根。编辑快照的 64 MiB 上限及现有全量离线 `Dataset` 的限制继续生效；不能据此宣称 64 km 世界可以作为一个完整源快照进入编辑器。

## 可复现命令

大数据目录使用 E 盘，避免占满仓库所在盘。下列目录必须为新目录；生成器不会覆盖已有证据。

```powershell
$env:CARGO_TARGET_DIR = 'E:/3dgs/output/myth-terrain-p3-p5-target'
$env:CARGO_PROFILE_DEV_DEBUG = '0'
$env:CARGO_PROFILE_TEST_DEBUG = '0'
$env:CARGO_INCREMENTAL = '0'
cargo build -p myth_terrain --bin myth-terrain-scale --release

$fixtureExe = "$env:CARGO_TARGET_DIR/release/myth-terrain-scale.exe"
$fixtureBase = 'E:/3dgs/output/myth-terrain-p9-20261018/fixtures'
& $fixtureExe "$fixtureBase/world-8" --tiles 8 --workers 4
& $fixtureExe "$fixtureBase/world-64" --tiles 64 --workers 4
& $fixtureExe "$fixtureBase/world-256" --tiles 256 --workers 4
& $fixtureExe edit "$fixtureBase/world-256/source.myth-terrain" `
  'E:/3dgs/output/myth-terrain-p9-20261018/local-edit'
```

运行 `terrain_scale` 时用 `--root` 指向独立生成的 `cooked.myth-terrain`，不在启动时烘焙整个世界。`--headless` 用于离屏，省略后运行实际窗口；`--basic` 切换 BasicForward。`--output` 指向独立运行目录。构建需启用 `terrain`、`winit` 及逐 pass GPU 计时所需的 `rdg_bench_support`。

初始访问称为“冷运行时状态”，表示新 Renderer/runtime；不声明操作系统磁盘缓存已清空。热驻留阶段保留解码页；卸载再加载阶段释放 runtime/GPU 页，但可能继续使用根、已读索引和操作系统缓存。逐帧日志应保留这些边界。

一键执行 CPU、实际 HTTP 故障回归、局部编辑、三档 HF、16 km Basic/native、生态重载矩阵及 64 km 中央/末端工作流：

```powershell
./scripts/validate-terrain-scale.ps1 `
  -OutputDirectory 'E:/3dgs/output/myth-terrain-p9-new-run' `
  -FixtureDirectory 'E:/3dgs/output/myth-terrain-p9-20261018/fixtures' `
  -TargetDirectory 'E:/3dgs/output/myth-terrain-p3-p5-target' `
  -PythonExecutable python -Gpu -Native -NvidiaTelemetry -ExtendedRoutes
```

首次没有夹具时添加 `-GenerateFixtures`。复用已有夹具会核对已完成验证的报告、根 SHA256 和全部容器文件长度；运行时对实际访问的索引和 payload 再认证。这不等于每次重跑都全量重读 9 GiB 数据。输出目录必须为空，失败证据不会自动覆盖。CPU 与 GPU 工作按顺序执行；性能测量期间不要并行运行资产处理或其他 GPU 负载。

## 索引与验证开销的范围

公开 `ContainerIndex::parse` 会先校验 Root，再校验引用、目录和页集合。Root 校验会遍历 Region 引用，因此完整生成后逐容器验证会重复扫描根；这项成本与运行时 payload 驻留不同。未经实测，不把索引开销描述成已优化为常数。若增加已验证根的复用入口，必须保证调用方无法在验证后修改根并继续使用旧证明。

根元数据、访问过的容器索引、payload、几何、碰撞 pins、GPU 资源和探针日志需分开报告。引擎统计覆盖其明确记账对象；它们不能直接称为进程 RSS 或整张显卡 VRAM。世界扩大导致根和索引增长，不代表全部 payload 常驻；同样，固定 payload 预算也不代表总索引大小与世界范围无关。

## 写实材质的共享数组

实际 2K PBR 输入暴露了原来的每页重复准备问题：四层材质的 albedo 与 normal/PBR 两组数组共需 128 MiB CPU 像素，加 mip 后约 170.7 MiB GPU 存储，重复到每个地形页会很快超过预算。P9 将这两组不可变数组在相同层 palette 和作者资源之间共享；每页只独立生成 WGHT、材质对象和 UV/过渡 uniform。静态作者 Image 以确切 Arc 分配借读，不再为每个页复制全部作者图。

共享键包括 palette 顺序、Material/Texture/Image 的分配身份与版本、material canonical binding stamp 及资产存储身份。层 UV 周期仍从当前 Root 为每页重新计算，不改变共享像素数组。作者材质发布变化、资源替换或 palette 变化不会误用旧数组。

查找缓存最多保留 64 个 live 弱引用，不拥有像素资源。active、staging 和等待 GPU fence 的 retired 材质持有真正的 Arc；最后一个 owner 释放后才删除生成数组。总预算按实际共享分配计一次；阶段统计按 active、staged、retired 的顺序归属，三者可以直接相加。上传预算只在首次创建时计入层数组，后续页只计新 WGHT。作者原图由作者资产系统持有，须在进程内存分析中另列，不能伪装成地形生成数组的释放量。

真实 GPU 回归还验证：卸载其中一个实例并跨过退役 fence 后，另一实例仍使用原 GPU generation；最后一个实例卸载后，生成数组才从 CPU/GPU 缓存移除，作者图像仍保留。单看 Arc 计数或绘制列表不足以证明这条生命周期。

## 写实示例暴露的组合资产问题

线性几何原先只有 position/normal，绑定实际带贴图的 PBR 材质时缺少 shader 所需 UV。道路、桥面和水面现在使用 4 m 周期的全局 XZ UV，洞壁按主法线选取竖向投影；整数地址在转为浮点局部坐标前完成周期归约。CPU 回归覆盖高正负地址和跨分区连续性，GPU 回归把真实贴图绑定到桥面和水面，并验证卸载。

线性 sidecar 的地形依赖摘要原先包含 Source 中全零权重层，而 cooker 会删除这些层，造成未修改地形的 Cooked 资产被拒绝为 stale。摘要现在仅忽略全部为零的层，保留有权重层的 ID 和数值；实际重绘仍拒绝旧 sidecar。规范化旧资产的摘要不变，兼容入口继续接受原始 v1 精确摘要。具体兼容边界见[文件格式](/zh/architecture/terrain-format)。新增回归执行真实 Source→Cooked→发布→读回，不只比较摘要函数自身。

## 验证入口和已知检查边界

- `myth_terrain --all-targets`：57 项通过，包含真实格式、构建、编辑恢复、线性依赖和查询。
- `myth_assets` 的 runtime、streaming、collision_streaming、material、content_streaming、linear_streaming：32 项通过，包含原子切换工作区、预算降级和孔洞保护、真实本地 HTTP Range 延迟/取消/损坏/断连、同 URI 修订替换。
- `myth_render` 的 `terrain_` 过滤回归 11 项及启用 `debug_view` 的原点迁移速度缓冲回归 1 项通过，包含真实 GPU 的 HF/Basic、接缝、morph、资源重建和共享数组最后 owner 释放，也包含 shader/UV 的 CPU 检查。不是把 12 项全部称作 GPU 实测。
- `cargo check -p myth_editor --all-targets` 通过；无默认特性的 `myth-engine` 检查通过。示例以 release 和 `terrain,rdg_bench_support` 构建并执行。
- `myth_terrain` 严格 Clippy 通过。`myth_assets` 严格 Clippy 未通过：依赖及该 crate 有既有浮点比较、命名、循环等告警。本次引入的一条初始化告警已修复；未为得到绿色输出而全局忽略告警或改动无关算法。
- 文档源码检查、VitePress 独立输出目录构建及构建后链接检查通过；输出位于 `D:/myth/output/terrain-p9-20261018/docs-site`。

离屏 GPU、原生窗口固定路径、完整工作流和人工美术验收是不同证据层。自动固定镜头不等于已完成人工自由漫游/完整游戏试玩。规模场景采用单地表层且没有植被侧车；[杉林 showcase](/zh/guide/terrain-showcase) 的地表、内容、阴影和水面单独检查，已完成离屏与原生窗口各三个固定镜头及正常退出，不能把两者组合推导成已验收的 64 km 全植被商业地图。
