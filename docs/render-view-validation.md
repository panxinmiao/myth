# 多视图改造的验证与性能基线

本文落实[架构契约](render-view-architecture.md)和[重构评估](render-view-refactor-assessment.md)中的验收边界。新增测试和迁移结果需按实际完成情况记录；下面的目标矩阵不是已通过的测试报告。

本里程碑归类为 **Architecture or maintainability improvement**，遵循[仓库性能验证政策](../scripts/README.md)。直接消费者是编辑器主视图、相机监视器，以及接下来使用独立场景的素材预览。收益是场景唯一更新、逐视图历史与提交独立、相机和输出可组合；不以性能加速作为成立条件，但单视图必须保持非劣。

固定起点 `A0 = 556343e7d342e825da0876868214a94a2a40da31`。每个阶段对比直接父提交，最终组合再对比 A0，不能用连续更换基线掩盖累计退化。不要在执行前后修改被测源码，不要将调试构建与 Release 数据混比。

本次最终整帧比较预先固定：`FullOff` 为主要单视图工作负载，`NoDraw`、`Untextured`、`FullAuto` 为控制项；使用 DX12、8 个 ABBA/BAAB block、每进程 10,000 帧预热和 200,000 帧测量。比较固定 A0 与最终实现提交，原始数据不混入其它并行构建或 GPU 测试。当前直接父提交只有 M0 验证脚本和文档，与 A0 的被测运行时代码相同。

## 捕获现有 CPU 基线

[`capture-render-view-baseline.ps1`](../scripts/capture-render-view-baseline.ps1) 串行调用现有 bench，使用 `--locked --offline --profile release -j 1`、`CARGO_INCREMENTAL=0`，显式启用 `winit,gltf,http,advanced_noise,rdg_bench_support`。脚本不切换分支、不清理构建缓存、不修改全局 Git 配置，也不启动编辑器或模型服务。

先检查命令。`-SourceRoot` 可以是独立工作树，`-CargoTargetDirectory` 可以复用构建缓存；这两者与结果目录独立：

```powershell
pwsh scripts/capture-render-view-baseline.ps1 -Stage before -Case Quick `
    -SourceRoot D:/myth-engine/target/multiview-baseline/source `
    -CargoTargetDirectory D:/myth-engine/target -PlanOnly
```

最小实测去掉 `-PlanOnly` 并使用 `-Suite RenderWorld`。`-Suite Morph` 和 `-Suite Allocations` 可以分批执行；默认 `-Suite All` 串行执行三个程序。不要在共享 Cargo target 下同时运行多个构建或基准。

```powershell
# 起点从固定 A0 工作树获取；无需修改正在工作的 checkout。
pwsh scripts/capture-render-view-baseline.ps1 -Stage before -Case Quick `
    -SourceRoot D:/myth-engine/target/multiview-baseline/source `
    -CargoTargetDirectory D:/myth-engine/target

# 当前候选提交保持干净后，使用同一组 Case/Suite 和相同构建环境。
pwsh scripts/capture-render-view-baseline.ps1 -Stage after -Case Quick

# 阶段验收保留完整 CPU workload。
pwsh scripts/capture-render-view-baseline.ps1 -Stage after -Case Full
```

源目录默认必须干净；`-AllowDirty` 仅用于临时诊断，manifest 会标记为非权威来源。运行结束再次检查提交、工作树状态和锁文件/manifest 摘要，变化会使 capture 失败。该检查不能让同时编辑的目录变成可复现实验，应优先使用不可变提交的独立 checkout。

如果旧版 Git 不支持以 `-c safe.directory=<所选目录>` 读取不同用户创建的工作树，可通过 `-GitExecutable <新版 git.exe>` 指定现代 Git，或在拥有该工作树的账户下运行。脚本不写入全局信任规则。

每次运行写入全新的 `target/render-view-baselines/<label>-<before|after>-<commit>-<UTC时间>-<随机ID>/`：

- `manifest.json`：提交、工作树状态、Cargo.lock 与 workspace manifest 的 SHA-256、rustc/Cargo 详细版本、OS/CPU 信息、构建控制变量、命令参数、耗时、退出码与完成状态。
- `Cargo.lock.snapshot`、`Cargo.toml.snapshot`：固定依赖和 profile 声明，配合提交身份复查构建配置。
- `*.stdout.log` / `*.stderr.log`：逐程序日志，包括 Cargo 编译诊断；运行中也可以读取。失败和超时保留已收集数据，命令以失败退出，不继续后续程序。
- `criterion/`：该次捕获独享的 Criterion 原始样本与估计。不会覆盖另一轮的 `before`，也不会把旧的默认 `target/criterion` 数据混进来。

`Quick` 只减少 workload，不改变 bench 内部预热和采样定义：RenderWorld 运行静态 1 与 10,000 个对象；Morph 运行 1 与 32 个 target。`Full` 执行全部现有 case。allocation probe 没有过滤 CLI，两个级别均完整执行其断言。Quick 是便于发现明显问题的筛查，Full CPU 微基准也不等于整帧正式验收；脚本不会自动生成“性能通过”的结论。

## 三个基准实际测量什么

| 基准 | 测量范围 | 没有覆盖的部分 |
| --- | --- | --- |
| [`rdg_render_world_bench`](../benches/rdg_render_world_bench.rs) | 真实 Scene / AssetServer / Mesh 的增量 extraction 同步；1、1k、10k、100k 静态场景，单个/1%/全部 transform 变化，拓扑重建与场景交替 | authoring、验证和 consumer acknowledgement 在计时外；不测完整 Scene 更新、渲染准备或 GPU 帧 |
| [`rdg_morph_cpu_bench`](../benches/rdg_morph_cpu_bench.rs) | 实际 `Mesh::prepare_morph_uniforms`，包含相同/分离 target、previous-only 与 256 选 128 等 packing | fixture 创建、setter、历史 commit 和首次 lazy buffer 分配在计时外；不证明逐视图历史正确或整个新 history 路径无成本 |
| [`rdg_allocation_probe`](../benches/rdg_allocation_probe.rs) | 线程内独立 allocator 计数，RDG retained topology、DrawDemand、scene pipeline、Material 事务、Morph packing/history membership 等稳态断言 | 不计其他线程，不测整帧 GPU 内存或完整 SceneFrame 发布；dealloc 可能包含上一拓扑退役，不能当净泄漏指标 |

计时与 allocator instrumentation 使用不同程序，避免为了计数改变 Criterion 被测时序。对于新增路径，必须增加直接覆盖的 workload 或计数断言，不能因为旧 bench 通过就声称新路径“零分配”。另外保留 `rdg_material_scene_cpu_bench` 作为材质/资源同步控制项；主脚本暂不自动执行它。

## 已有正确性回归入口

GPU 测试需本机可用适配器。串行运行便于隔离设备负载，GPU 初始化失败不应登记为通过：

```powershell
$env:CARGO_INCREMENTAL = '0'
cargo test -p myth_render --lib --locked --offline -j 1 offscreen_ -- --test-threads=1
cargo test -p myth_render --lib --locked --offline -j 1 abandoned_composer_is_transactional_across_diagnostics_assets_and_history -- --test-threads=1
cargo test -p myth_render --lib --locked --offline -j 1 surface_acquisition_failure_does_not_advance_render_world_transform_history -- --test-threads=1
```

在 A0，`offscreen_` 覆盖目标 extent 验证、同 device 不同输出/设置/frame state，以及 observer 不提前消费主视图 mutation/Morph/helper 状态。最后一个测试验证的是旧 owner/observer 适配器，不是目标的平等 ViewInstance 关系；迁移后应以新契约回归替代或明确保留兼容测试。

编辑器可执行文件更新后，既有 UI/GPU smoke 使用 `target/release/myth_editor.exe --smoke-test`。它可以捕捉画中画、编辑器画面和面板接入问题，但不代替以下历史、调度与失败语义测试。

## 本次改造需要补齐的契约矩阵

| 契约 | 必须观察的结果 |
| --- | --- |
| 同一场景双相机 | 同一已发布场景结果被消费两次；动画、Behavior 和其他模拟只推进一次 |
| 同一相机双视图 | 不同 extent / AA 独立，源 Camera 不被 resize / jitter / cut 消费改写 |
| 渲染顺序与移除 | A→B、B→A 一致；任意视图关闭后剩余视图继续同步，无“必须最后运行”的主视图 |
| 快慢视图 | 刚体、骨骼与 Morph previous 各自对应该视图上次成功提交，跳过模拟帧不会借用另一视图 previous |
| 失败与放弃 | 目标获取失败、构图放弃或提交前失败不推进视图历史；已完成场景同步与视图失败独立 |
| 暂停与重复消费 | 同一个 SceneFrame 可多次渲染使 AA 收敛，场景 tick 不变；重复显示已有输出不再 render |
| 绑定与资源切换 | 更换场景/相机/设备代次后，旧历史和资源命名空间不能串用 |
| 单视图成本 | 无新增全量快照/遍历、热路径分配、隐藏历史副本、输出 pass/copy/submit 或多余离屏纹理 |

新增回归应落在实际层次：纯 CameraSample / ViewState / history 状态机用 CPU 测试；实际 GPU 提交、uniform 区间和图像用 headless 测试；应用更新次数与输出复用用调用方测试。根实施任务负责在代码落定后补充确切测试名称与结果，本文不臆造尚不存在的命令。

## 完整性能验收还需要什么

记录渲染路径、GPU-driven 模式、AA、分辨率、镜头、资产与输入轨迹，固定 CPU/GPU/驱动及电源模式。既覆盖冷启动，也覆盖充分预热的 steady state；至少包括静态大场景、骨骼/Morph 动画和 Gaussian。多视图额外记录刷新比例、视图创建/销毁和隐藏行为。

CPU 同步微基准之外，采集整帧 CPU p50/p95、GPU frame/pass 时间、上传字节和纹理/缓冲驻留量。`RdgRenderWorldSnapshot` 提供 dirty/visited/reused/rebuilt/retained bytes 等现有计数。`rdg_bench_support` 下的 GPU timestamp 为异步测量；`gpu_total` 只覆盖统一 encoder，不能隐去 encoder 以外的 queue-owned upload 成本。正常发行配置不为了验收增加 readback、wait 或遍历。

整程序正式统计继续使用既有 `scripts/compare-render-world.ps1` 的隔离 revision 与 ABBA/BAAB 比较，运行前声明 primary/control arms。其正式样本门槛与 no-regression 判据以 `scripts/README.md` 为准；上述 CPU capture 不替代它、不降低它的门槛。针对改造，2%–3% 的可重复变化应触发调查；低于报警线但有明确新增工作的成本也要解释，不能视为允许支付的固定开销。

最终记录必须区分：确实执行且通过的正确性测试、采样范围内的性能结果、尚未测到的平台或 workload。单视图无成本是实测与计数共同约束，不能仅靠类型抽象或静态审查作保证。

## M0 实际捕获记录（2026-09-17）

已从固定 A0 **`556343e7d342e825da0876868214a94a2a40da31`** 的干净隔离工作树完成 `Quick / All / before` 捕获，三个程序均 exit 0。结果目录：

```text
target/render-view-baselines/multiview-before-556343e7d342-20260916T215959061Z-3331daf7/
```

构建为 rustc 1.97.1 / Cargo 1.97.1、Windows x64、Release、`CARGO_INCREMENTAL=0`；依赖锁摘要为 `8E781A90107A011D76C3E670E937B5C4A7EE468F55180D43E023CB103119D0AE`。完整参数与主机信息以该目录 `manifest.json` 为准。

下表原样归纳 Criterion 输出的时间估计区间和中心值，单位 ns，**不是整帧耗时**：

| workload | 下界 | 中心值 | 上界 |
| --- | ---: | ---: | ---: |
| RenderWorld 静态 1 个对象 | 204.05 | 209.35 | 213.99 |
| RenderWorld 静态 10,000 个对象 | 221.47 | 231.45 | 240.36 |
| Morph 相同 indices / 1 个 target | 19.913 | 20.107 | 20.340 |
| Morph 相同 indices / 32 个 target | 234.14 | 237.57 | 240.85 |

allocation probe 的完整断言集通过：其既有稳态零分配 workload 保持为零。预期非零分配仍被准确记录：两个 256-target Morph 压力 case 各分配/释放一次 2,048 B；首次 lazy Morph uniform materialization 分配一次 2,112 B，之后的 warm 路径为零。这不能推断尚未接入的 SceneFrame 或多视图路径也已通过分配验收。

**本次捕获期间存在其他 Cargo 编译进程，CPU 争用与负载不受控。** 因此这轮数据只证明基线程序可执行、结果可保存及已有分配断言通过；时间数值是初始诊断证据，不能用于严格的性能退化/非劣结论。正式比较需要在无并行构建或其他重负载条件下，重新对 A0 与最终候选执行相同 workload 的配对测量，并完成前文要求的 GPU、整帧和新增路径验收。
