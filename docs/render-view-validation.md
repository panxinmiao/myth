# 多视图改造的验证与性能基线

本文落实[架构契约](render-view-architecture.md)和[重构评估](render-view-refactor-assessment.md)中的验收边界。功能测试的实际结果、已知限制与性能实验分别记录；契约目标不能替代实测结果。

本里程碑归类为 **Architecture or maintainability improvement**，遵循[仓库性能验证政策](../scripts/README.md)。直接消费者是编辑器主视图、相机监视器，以及接下来使用独立场景的素材预览。收益是场景唯一更新、逐视图历史与提交独立、相机和输出可组合；不以性能加速作为成立条件，但单视图必须保持非劣。

固定起点 `A0 = 556343e7d342e825da0876868214a94a2a40da31`。每个阶段对比直接父提交，最终组合再对比 A0，不能用连续更换基线掩盖累计退化。不要在执行前后修改被测源码，不要将调试构建与 Release 数据混比。

实现已提交为 **`3a6bc4b3964082ca45bf0709129ec62dcc597690`**。其直接父提交 `fa58d1c3be1fb59789a8f51c6243fca6f7bdd475` 只有 M0 验证脚本和文档，与 A0 的被测运行时代码相同。

最终候选固定为 **`0b8db46bf2266b35c0e78730c83614dec8a81b6f`**，包括资源布局恢复 `a91f2d4a` 和验证工具。该候选的干净隔离工作树用于最终 CPU 捕获；GPU 和整帧比较分别导出相同提交。后续文档补充不改被测运行时代码。

本次最终整帧比较预先固定：`FullOff` 为主要单视图工作负载，`NoDraw`、`Untextured`、`FullAuto` 为控制项；使用 DX12、8 个 ABBA/BAAB block、每进程 10,000 帧预热和 200,000 帧测量。比较固定 A0 与最终实现提交，计时期间不执行其它并行构建或 GPU 测试。128 个进程已全部完成，四项均通过政策 v2 的非劣门禁；`FullOff` 中位数触发 +1% 提醒，完整结果与限制见后文。若后续修改被测代码，必须重新固定候选，不能沿用旧结果。

## 功能验证记录（2026-09-17）

下表为本轮实际执行结果。普通配置、all-features 配置与定向测试存在重叠，不能相加作为独立测试总数。`ignored` 保留其原有含义，不计为通过。

| 范围 | 已执行结果 | 说明 |
| --- | --- | --- |
| `myth_render`，all-features | **813 通过** | 包含多视图真实 headless GPU 提交、历史隔离、输出代次与 prepared camera 失效回归；这是正确性验证，不是 GPU 性能结论 |
| `myth_assets`，all-features | **225 通过，2 项既有 ignored** | 包含 5 项新增 SOG 多消费者需求回归 |
| `myth_assets`，普通配置 | **38 通过** | 验证不启用可选资源功能的路径 |
| `myth_scene`，all-features | **88 通过** | 覆盖只读相机采样、逐视图相机状态、场景发布及 mutation journal；此前普通配置另有 66 项通过 |
| `myth_app`，all-features | **26 通过** | 应用与 Engine 接入回归；此前普通配置另有 12 项通过 |
| `myth_resources`，all-features | **76 通过** | 包括 15 项 Mesh / Morph 回归；已使用 120 B 布局复跑 |
| `myth_scene`，文档测试 | **1 项普通示例、2 项 compile-fail 通过；8 项既有 ignored** | 编译失败示例验证发布期间的借用限制；ignored 示例不计为通过 |
| `myth_scene_io`，all-features `--tests` | **共 116 通过** | 场景 IO 的单元及集成测试 |
| editor，all-features `--tests` | **共 664 通过，3 项既有 ignored** | 包含 383 项 library 测试与完整集成测试；覆盖动画、素材库、项目工作流及内置演示场景，未将需本机大型 GLB 的 ignored 用例计为通过 |
| preview | **12 项普通测试通过；1 项 opt-in GPU 测试另行执行通过** | GPU 用例验证 letterbox、TAA、放弃与重试等行为，原本的 ignored 标记不作为通过依据 |
| Release editor GPU smoke | **26 个界面 / 视口检查通过** | `--smoke-test`；已人工视检 `target/editor-camera-tools.png` 的主视口、相机 helper 与独立监视器输出 |
| Release previs smoke | **完整验收通过** | `--previs-smoke-test`；两轮各 120 帧、精确静帧 / 姿态、保存重开、取消和禁止覆盖 |

最终候选的 Release editor 已重新构建（`target/multiview-final-editor-release.log`，exit 0），以上两套 smoke 随后再次执行成功；日志为 `target/multiview-final-editor-smoke.log`、`target/multiview-final-previs-smoke.log`。最终可执行文件 SHA-256 为 `2FEAFF926523C6DF07240B4A8BCED43AFE36E4440EA78D727AE931E12C50E064`。核心 all-features 原始日志为 `target/multiview-recovery-core-tests.log`，完整编辑器 / IO / preview 测试为 `target/multiview-recovery-editor-io-tests.log`，显式 preview GPU 测试为 `target/multiview-recovery-preview-gpu.log`。

关键契约的测试入口如下，完整测试名与断言以源码为准：

| 覆盖内容 | 测试入口 |
| --- | --- |
| 不同尺寸 / AA、只读相机、cut 与 jitter 提交时序 | [`camera/view.rs`](../crates/myth_scene/src/camera/view.rs)，包括 `independent_sizes_and_aa_never_mutate_authored_camera`、`abort_retries_jitter_and_cuts_until_successful_submission` |
| 一次发布、多消费者及落后消费者安全同步 | [`scene_frame.rs`](../crates/myth_scene/src/scene_frame.rs)，包括 `publication_flushes_once_and_all_views_borrow_the_same_scene`、`skipped_publication_fails_closed_for_a_slow_consumer` |
| 双相机 / 双 backend、交换顺序、快慢视图、GPU-driven Required、相同资源 handle 的不同命名空间 | [`renderer/multiview_tests.rs`](../crates/myth_render/src/renderer/multiview_tests.rs)，包含真实提交和图像 / GPU 数据检查 |
| Skin / Morph previous、失败回退与逐视图重置 | [`graph/view_pose.rs`](../crates/myth_render/src/graph/view_pose.rs)，包括 `skeleton_history_ignores_simulation_ticks_and_other_views`、`slow_morph_view_keeps_its_own_last_submitted_pose` |
| 旧 prepare 不提交新 pending、resize / backend 失效、取消及初始化早退 | [`view.rs`](../crates/myth_render/src/view.rs) 与 [`renderer.rs`](../crates/myth_render/src/renderer.rs) 中的 prepared camera 回归；GPU 测试同时验证同尺寸 resize 为 no-op |
| SOG 消费者保留 / 替换 / 取消、跨 renderer、独立时间域与 legacy 共存 | [`gaussian_stream.rs`](../crates/myth_assets/src/gaussian_stream.rs) 中 5 项 `view_demands_*` 测试 |

全工作区已执行 Clippy `--workspace --no-deps --all-targets --all-features`，退出码为 0，但仍有既有告警；添加 `-D warnings` 的检查被原有 Gaussian、collision 等告警阻断，不能登记为无告警通过。新增告警已修正并复查，最终日志为 `target/multiview-final-workspace-clippy.log`。全仓格式检查仍报告既有格式差异（其中 61 个文件与 A0 相同，原始日志 `target/multiview-fmt.log`）；变更文件的 rustfmt 与 `git diff --check` 已通过。

## 捕获现有 CPU 基线

[`capture-render-view-baseline.ps1`](../scripts/capture-render-view-baseline.ps1) 串行调用现有 bench，使用 `--locked --offline --profile release -j 1`、`CARGO_INCREMENTAL=0`，显式启用 `winit,gltf,http,advanced_noise,rdg_bench_support`。脚本不切换分支、不清理构建缓存、不修改全局 Git 配置，也不启动编辑器或模型服务。

先检查命令。`-SourceRoot` 可以是独立工作树，默认构建目录为 `target/render-view-builds/<完整提交 OID>`；每个 revision 的本地 crate 缓存与结果目录分别隔离。`-CargoTargetDirectory` 可显式覆盖，但不同 revision 不应共用同一目录：

```powershell
pwsh scripts/capture-render-view-baseline.ps1 -Stage before -Case Quick `
    -SourceRoot D:/myth-engine/target/multiview-baseline/source -PlanOnly
```

最小实测去掉 `-PlanOnly` 并使用 `-Suite RenderWorld`。`-Suite Morph` 和 `-Suite Allocations` 可以分批执行；默认 `-Suite All` 串行执行三个程序。不要在共享 Cargo target 下同时运行多个构建或基准。

```powershell
# 起点从固定 A0 工作树获取；无需修改正在工作的 checkout。
pwsh scripts/capture-render-view-baseline.ps1 -Stage before -Case Quick `
    -SourceRoot D:/myth-engine/target/multiview-baseline/source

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

### 构建缓存隔离复核

最初两个工作树共用 `target`。候选捕获 `multiview-after-3a6bc4b39640-20260916T234445351Z-5753219c` 在编译时误复用了旧版 `myth_scene` / `myth_resources` / `myth_assets` 产物，以不存在 `CameraSample`、`publish_frame` 等错误退出 101，没有生成有效候选样本。这是跨 revision 构建缓存的隔离问题，不能解释为已测得的运行时退化。

因此同一共享目录下的 `multiview-before-556343e7d342-20260916T234020954Z-ca454046` 即使所有程序成功，也只保留为诊断记录；最终比较重新从两个独立 target 构建。捕获脚本现已默认按完整提交 OID 隔离构建目录，`PlanOnly` 同时验证两个 revision 得到不同路径且不创建目录。

## 三个基准实际测量什么

| 基准 | 测量范围 | 没有覆盖的部分 |
| --- | --- | --- |
| [`rdg_render_world_bench`](../benches/rdg_render_world_bench.rs) | 真实 Scene / AssetServer / Mesh 的增量 extraction 同步；1、1k、10k、100k 静态场景，单个/1%/全部 transform 变化，拓扑重建与场景交替；两版均在计时内确认 Scene journal | authoring、验证和 retained RenderWorld consumer acknowledgement 在计时外；不测完整 Scene 更新、SceneFrame 发布或 GPU 帧 |
| [`rdg_morph_cpu_bench`](../benches/rdg_morph_cpu_bench.rs) | 实际 `Mesh::prepare_morph_uniforms`，包含相同/分离 target、previous-only 与 256 选 128 等 packing | fixture 创建、setter、历史 commit 和首次 lazy buffer 分配在计时外；不证明逐视图历史正确或整个新 history 路径无成本 |
| [`rdg_allocation_probe`](../benches/rdg_allocation_probe.rs) | 线程内独立 allocator 计数，RDG retained topology、DrawDemand、scene pipeline、Material 事务、Morph packing/history membership；本轮新增干净 SceneFrame 发布与逐视图 camera / pose history 稳态断言 | 不计其他线程，不测完整 GPU 帧、GPU 内存、拓扑变更或所有失败路径；dealloc 可能包含上一拓扑退役，不能当净泄漏指标 |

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

## 验收契约与覆盖边界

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

回归分层验证这些契约：纯 CameraSample / ViewState / history 状态机用 CPU 测试；实际 GPU 提交、uniform 区间和图像用 headless 测试；应用更新次数与输出复用用调用方测试。已执行范围见前文功能记录。单视图成本还需分配实验和正式整帧比较，不能由功能测试通过推导；新增路径分配结果已在下节登记，正式整帧结果在后文单独记录。

## 新路径 allocation 实验记录

最终候选的 `Full / All / after` 捕获已完成，三个程序均 exit 0。结果目录为 `target/render-view-baselines/multiview-after-0b8db46bf226-20260917T013911681Z-26269449/`，`manifest.json` 记录干净源码、工具链、参数与完成状态，`allocations.stdout.log` 保存以下直接工作负载结果：

| 新增工作负载 | 测量约定 | 最终执行记录 |
| --- | --- | --- |
| `view_publication`：1 / 10,000 个节点，1 / 2 个视图 | 干净场景发布、相机 prepare 与模拟成功 commit；预热 32 次，计数 128 次；不初始化 Renderer 或提交 GPU | 四个 case 的 alloc / zeroed / realloc / dealloc 及对应字节全部为 0 |
| `view_pose`：`(joints, targets)` 为 `(1, 1)`、`(128, 32)`、`(256, 128)` | 逐视图 Skin / Morph history 复用已分配存储；预热 32 次，计数 128 次 | 三个 case 的 alloc / zeroed / realloc / dealloc 及对应字节全部为 0 |

这些断言只约束指定线程和已预热路径的分配，不证明创建视图、首次资源上传、资源切换或整个 Renderer 生命周期零分配，也不能单独给出耗时非劣结论。

首次独立候选捕获的两个计时程序成功，但 allocation fixture 在 10,000 节点 / 双视图用例失败：一个变换遍历 scratch 缓冲从 1,310,720 B 缩至 5,120 B，记录一次 realloc。这是 A0 已有的每 300 次空闲确认执行的 `shrink_to(64)`；`acknowledge_render_mutations` 与 A0 内容相同，变换容量回收逻辑也未改动。两个用例累计跨过该维护阈值，不代表新增的逐帧分配。

修正后的 fixture 先发布并确认构建结果，单独记录 journal / transform 容量回收，再执行原来的 32 次预热与 128 次测量；所有全零分配断言保持不变。这明确区分了创建大场景后的容量退役和持续稳定运行，没有关闭运行时回收机制。首次失败的完整记录保留在 `target/render-view-baselines/multiview-after-3a6bc4b39640-20260917T000638091Z-0bb77f79/`。

## 普通网格的常驻存储复核

在各自独立构建产物上用相同 `size_of` 程序测得，Windows x64 的 A0 `Mesh` 为 128 B，M1 为 152 B；`LazyMorphUniformBuffer` 分别为 16 B 与 24 B。新增 author revision / generation 与 vertex count 使没有 Morph 的普通网格也承担了额外存储，不能只用热路径 allocation 为零来掩盖这一点。

因此增加一个受限的存储恢复实验：将可选 Morph 状态移到 `Option<Box<MorphState>>`，保留公开的 lazy uniform 类型和兼容接口。目标是普通刚体常驻尺寸不超过 A0，控制项为 Morph packing、Scene IO、克隆 / 重置语义、逐视图历史和稳态分配。显式初始化 Morph（包括显式的空 target 集）会增加一次冷态分配及间接访问；不会将该代价描述为不存在。新建刚体、glTF 刚体加载与 Scene IO 刚体加载均不初始化该状态。

将全部 Morph 状态移到 Box 的第一种布局实测为 96 B，所有分配断言通过，但交替配对的 Morph 控制项显示 32 / 128 target 等计算变慢，因此未接受这版布局。原始八进程控制项、哈希及被拒绝的二进制 / 源码保存在 `target/render-view-baselines/morph-storage-paired-controls-20260917/`。随后测试保留 current weights 的内联 Vec、只将历史与版本状态放到 Box 的布局，以保持 packing 的热数据访问方式；最终候选和复核结果见下文。

第二种布局实测 **120 B**，比 A0 少 8 B、比 M1 少 32 B；显式 Morph 状态的冷态 Box 为 48 B，克隆该状态也会分配。`target/multiview-inline-allocation.log` 中全部稳态断言通过。`target/render-view-baselines/morph-inline-current-paired-controls-20260917/` 的两个配对区块不再出现第一种布局中 Morph32 约 +21% 的退化；热点 packing 循环的生成指令与 M1 一致。这些是进入最终整帧验证的依据，不是整帧 gate 的替代。

小额控制项信号仍保留：M1 对第二种布局的 Morph32 两区块为 +1.12% / +2.80%（约 +2.55 / +6.31 ns），previous-only 为 +3.57% / +2.34%（约 +0.91 / +0.60 ns）。该基准调用 legacy `prepare_morph_uniforms`；常规逐视图 renderer 使用显式 previous slice 的 `pack_morph_uniforms`，不能直接将 legacy wrapper 的差异当作完整动画帧开销。

最终 Full 捕获中，`steady_same_top128` 曾出现 3.195 µs 的中心值，因此追加固定 A0 与最终候选的八进程 ABBA/BAAB 复核，完整 56 个点保存在 `target/render-view-baselines/morph-final-a0-paired-controls-20260917-verified-paths/`。各进程 exit 0，执行前后二进制哈希相同；没有删除离群值。候选该 case 的四个点为 2.516–2.685 µs，未重复出现前述高值。

| legacy Morph case | ABBA 变化 | BAAB 变化 |
| --- | ---: | ---: |
| active 1 | +17.98%（+3.64 ns） | +25.39%（+5.02 ns） |
| active 32 | +1.78%（+4.12 ns） | +2.48%（+5.59 ns） |
| active 128 | −0.65% | +0.36% |
| disjoint 32 + 32 | −0.90% | −0.93% |
| previous-only | +4.96%（+1.23 ns） | +4.08%（+1.00 ns） |
| same top 128 / 256 | −2.09% | +1.99% |
| independent top 128 / 256 | +1.29% | +0.74% |

最短 case 的固定成本不能简单归为噪声：A0 是单体 legacy prepare，最终兼容入口解析可选 metadata，再调用未内联的 `pack_morph_uniforms`，增加调用、分支及依赖访问。常规 renderer 的 [`ViewPose`](../crates/myth_render/src/graph/view_pose.rs) 直接调用 pack，签名未变时还会跳过重打包，不读取 legacy update_frames 或物化 legacy uniform。这些新增固定工作与兼容入口的实测代价相符，不证明所有动画工作负载均非劣，也不将约 20% 的短调用差异等同于整帧退化。

此前 A0 / M1 的两组 ABBA、BAAB CPU 诊断中，10,000 对象拓扑重建的 block 配对变化约为 +4.59% / +7.60%，1% transform 变化则不稳定。该结果触发上述布局调查，但不能单凭相关性认定布局是全部原因；原始样本保存在 `target/render-view-baselines/multiview-cpu-paired-repeat-20260917/`。恢复后的实际尺寸与控制项已在本节登记，最终整帧结果见后文。

## 补充 GPU 与资源诊断

[`capture-render-view-workloads.ps1`](../scripts/capture-render-view-workloads.ps1) 将两个固定 revision 导出到独立的测量快照，叠加完全相同的 [`render_view_workload_probe.rs`](../examples/render_view_workload_probe.rs) 和 timestamp helper，并记录叠加代码、完整源码树及二进制的 SHA-256。它不会修改被测工作树。`-CargoBuildRoot` 允许复用按 revision 分开的构建缓存，不允许两个 revision 共用同一 target。

预定诊断为 DX12、256 × 256、GPU-driven Off、120 帧预热 / 60 帧测量、ABBA 和 BAAB 各一个 block，共 8 个进程。每进程包含 BasicForward、HighFidelity、HighFidelity + TAA、HighFidelity + TAA + Skin/Morph、HighFidelity + Gaussian 五个程序化场景。形变夹具有 64 个 joint（joint 0 驱动顶点）和 32 个 Morph target，Gaussian 夹具有 81 个 splat；用于验证基础机制，不代表完整人物或大规模 Gaussian 的性能。

该实验启用 `rdg_bench_support,3dgs,wgpu/counters`，逐帧排空 GPU 时间戳，要求无丢失 / 映射错误、CPU facts 与 GPU 提交 ID 一致，并检查真实绘制和像素变化。冷 / 热内存快照取于 timestamp 采样及图像 readback 之前，但已经包含初始化时创建的 profiler ring；因此比较的是同样插桩的两边，不能将绝对数值写成普通发行配置的内存。

后端 allocator 和 HAL counters 是 GPU 分配记账，不是操作系统显存驻留。GPU `upload_prefix_ns` 表示 encoder 内上传前缀的时间，不能当作上传字节或全部 queue write 成本。通用上传字节和精确的 queue-submit / texture-copy 次数没有在本夹具中直接计数；图结构与资源数量比较只提供相应范围的证据。小样本、强制同步的 GPU 时序是诊断，不替代后面的非插桩整帧正式门禁。

诊断中的 `live_cpu_submissions` / `live_gpu_submissions`（部分 JSON 字段沿用 `live_*_draw_submissions` 名称）表示拓扑编译后 live semantic plan 的后端存在次数，不是实际 draw-call 数。空 draw list 也可能保留一个 CPU plan；这些计数发生在目标获取和执行之前。不能仅凭它们断言已绘出模型。本节的绘制证据来自独立像素检查，整帧 probe 的 ready root 则只证明模型实例创建或省略。

夹具在正式使用前经过两次修正。最初 64 个重合骨骼和 identity inverse bind 不能代表规范的蒙皮绑定，已改为以 mesh 为父级、具有非退化范围及对应 inverse bind 的骨架。进一步发现，旧版 headless 路径在初始化之后新建相机时，需要显式设置 viewport；遗漏后其默认 `1×1` 会放大 TAA jitter。夹具现对两版统一设置 `256×256`。这些是测试条件修正，不能据此断言引擎出现了同样的运行时缺陷。

原始失败与不等价画面保存在 `target/render-view-workloads/initial-3a6bc4b3/`、`debug-skin-3a6bc4b3/` 和 `bind-fixture-3a6bc4b3/`，不用于最终时序结论。修正后的 M1 对照保留在 `target/render-view-workloads/viewport-fixture-3a6bc4b3/`，最终布局另行捕获如下。

最终 `0b8db46b` 对 A0 的结果目录为 `target/render-view-workloads/final-0b8db46b/`，命令 exit 0，manifest 完成且前后源码、二进制和原始结果哈希通过检查。共 8 进程、40 个工作负载、2,400 个测量帧；没有时间戳丢帧或映射错误。以下均为插桩诊断，不是正式 GPU 非劣门禁：

| 工作负载 | 执行 Pass，两版相同 | 冷态 buffer / texture 数，A0 → 最终 | GPU 均值 µs，A0 → 最终 | 两个配对区块变化 |
| --- | ---: | --- | --- | --- |
| Basic | 1 | 29 / 12 → 29 / 12 | 4.723 → 4.728 | +1.28% / −1.07% |
| HighFidelity | 4 | 31 / 13 → 31 / 13 | 11.563 → 11.713 | +1.40% / +1.18% |
| HighFidelity + TAA | 6 | 33 / 19 → 33 / 19 | 41.500 → 41.527 | +0.96% / −0.83% |
| HighFidelity + TAA + Skin/Morph | 6 | 44 / 19 → 43 / 19 | 52.209 → 53.043 | +0.27% / +2.95% |
| Gaussian | 8 | 43 / 14 → 43 / 14 | 511.861 → 508.082 | −2.24% / +0.78% |

六类非 Gaussian PNG 在全部进程中各自逐字节相同。Gaussian 的三种结果在两版均有进程间变化，任意两种最多 18 / 65,536 个像素相差 1 LSB。Pass / 资源名称、声明 / 执行 / 折叠数量一致，没有新增历史纹理。Basic 冷暖态均为 5,636,096 B；Pose 冷态少一个 64 KiB buffer。暖态分配波动由 WGPU staging / indirect-validation 标签解释，排除这部分后，全部工作负载的分配名称、大小和数量一致。最终 Gaussian 对照中 A0 同时出现高低 staging 数量、候选均为低值；此前 M1 对照则候选出现高低值，因此不能把单次 staging 高值直接归为新架构固定开销。

RDG retained 总量全部相同；Pose 的 `last_attempt_active_bytes` 从 11,880 B 到 11,888 B，增加 8 B，未增加 retained 分配。这里的 CPU 计数不是所有对象内存的完整普查。形变图像分别确认 Morph / Skin 改变 3,328 / 2,593 个像素；Gaussian 稳态 source 为 2,624 B、上传为 0 B，不能扩展成一般资源上传量结论。

## 性能指标与覆盖边界

记录渲染路径、GPU-driven 模式、AA、分辨率、镜头、资产与输入轨迹，固定 CPU/GPU/驱动及电源模式。既覆盖冷启动，也覆盖充分预热的 steady state；至少包括静态大场景、骨骼/Morph 动画和 Gaussian。多视图额外记录刷新比例、视图创建/销毁和隐藏行为。

CPU 同步微基准之外，采集整帧 CPU p50/p95、GPU frame/pass 时间、上传字节和纹理/缓冲驻留量。`RdgRenderWorldSnapshot` 提供 dirty/visited/reused/rebuilt/retained bytes 等现有计数。`rdg_bench_support` 下的 GPU timestamp 为异步测量；`gpu_total` 只覆盖统一 encoder，不能隐去 encoder 以外的 queue-owned upload 成本。正常发行配置不为了验收增加 readback、wait 或遍历。

整程序正式统计继续使用既有 `scripts/compare-render-world.ps1` 的隔离 revision 与 ABBA/BAAB 比较，运行前声明 primary/control arms。其正式样本门槛与 no-regression 判据以 `scripts/README.md` 为准；上述 CPU capture 不替代它、不降低它的门槛。针对改造，2%–3% 的可重复变化应触发调查；低于报警线但有明确新增工作的成本也要解释，不能视为允许支付的固定开销。

最终记录必须区分：确实执行且通过的正确性测试、采样范围内的性能结果、尚未测到的平台或 workload。单视图无成本是实测与计数共同约束，不能仅靠类型抽象或静态审查作保证。

## 正式性能实验记录（2026-09-17）

**四项均通过预先声明的正式非劣门禁，`FullOff` 中位数触发提醒。** 这证明指定工作负载落在政策 v2 的非劣范围内，不证明绝对零开销、性能提升或所有 GPU 工作负载均无退化。GPU 时序仍采用前文单独登记的诊断证据。

首次短跑 `target/perf-results/multiview-short-0b8db46b/` 在第一个进程加载资产时失败，没有进入有效样本集：预期删除的环境变量在子进程中成为空值，`option_env!("MYTH_ASSET_PATH")` 因而生成空路径。随后明确设置 `MYTH_ASSET_PATH=examples/assets/` 并重新编译两端 probe。修正短跑 `target/perf-results/multiview-short-assets-0b8db46b/` 的 16 个进程均成功、输出均为 1600×900；1,000 帧预热 / 5,000 帧测量 / 1 block 的结果全部为 `INSUFFICIENT_SAMPLES`，不计为性能通过。正式批次沿用显式路径与同一组未插桩二进制。

正式预检最初要求源码等于 Git 内部 blob，但 Windows Git 2.36.1 在 `core.autocrlf=true` 时导出 CRLF，因此在计时前退出，未生成正式样本。新鲜导出确认它与已构建快照逐字节相同。校验现使用相同 revision 的新鲜 archive 作为精确导出参考，记录工具和配置；没有对文本或二进制做归一化，也不改动被测快照。失败日志保留为 `target/multiview-formal-preflight-crlf.*`。

| 记录项 | 实际执行与证据 |
| --- | --- |
| 固定 revision | A0：`556343e7d342e825da0876868214a94a2a40da31`；候选：`0b8db46bf2266b35c0e78730c83614dec8a81b6f`；分别由 git archive 导出，执行前后与新鲜导出逐文件比较原始 SHA256 清单 |
| 实验环境 | Windows 11 x64、i9-9900K（8 核 16 线程）、GTX 1080 Ti、驱动 32.0.15.8157、平衡电源模式、rustc / Cargo 1.97.1；前后主机、GPU / 驱动及电源记录一致 |
| 运行与结果目录 | 本地时间 10:35:24–12:52:34；完整 wrapper exit 0。正式证据位于 `target/perf-results/multiview-final-0b8db46b/`；日志 `target/multiview-formal.log`，完成标记 `target/multiview-formal.exit` |
| 单视图主要 / 控制工作负载 | DX12、BasicForward、固定 helmet glTF；主要 `FullOff`，控制 `NoDraw`、`Untextured`、`FullAuto`；8 个 ABBA/BAAB block，128 个进程各预热 10,000 帧、测量 200,000 个帧间隔，共 25,600,000 个测量间隔 |
| 构建与输出 | Release、locked、`CARGO_INCREMENTAL=0`，`advanced_noise,gltf,http,winit`，无 RDG 插桩；所有 128 个输出均为 1600×900 物理像素，逻辑窗口 1280×720 经 DPI 缩放 |
| 完整性 | `before.snapshot-validation.json`、`after.snapshot-validation.json`、`endpoint-validation.json` 均 complete；源码与新鲜导出相同，两个测量二进制前后 SHA256 不变；96 个模型工作负载创建 root，32 个 NoDraw 省略 root |
| 原始结果 | `raw.csv`、`revision-sample-counts.csv`、`aggregate.csv`、`paired-log-ratios.csv`、`paired-summary.csv` 及每进程 stdout / stderr；未删除样本、未提前截断、未重排或放宽门槛 |

二进制 SHA256 与工具链保存在 `toolchain-and-binaries.json`：A0 为 `ADEA74D9BA40357C0BB0D60EFA66D79BC7A15070A7657C8E3C78E3224DD6B7B6`，候选为 `E0B4154519786D928E3DEA286AE622B9E40F4A58127E9E3B823FA6094DF1A6CD`。`raw.csv` SHA256 为 `4B06E0F93E4CDFF50FD73EC64BB35B6BE69D2D7F1843812EDB9BF96C4427A8EF`，运行配置为 `1BF332134D6DCA99519781D5FBEAC357B505763E4119CAA5FF5C4FEE8134F47D`。

下表为 `paired-summary.csv` 的配对几何变化与 95% bootstrap 区间，每项 8 个完整区块、20,000 次重采样。政策要求 mean 与 median 区间上界分别不超过 +2%，配对 block-p95 变化低于 +5%；median 点估计超过 +1% 或 block-p95 超过 +3% 只产生提醒。

| 工作负载 | Mean 变化 [95% CI] | Median 变化 [95% CI] | 配对 block-p95 变化 | 判定 |
| --- | --- | --- | ---: | --- |
| FullOff，主要 | +0.702% [+0.130%, +1.342%] | +1.074% [+0.440%, +1.795%] | +0.227% | PASS；median 提醒 |
| NoDraw | +0.167% [−0.349%, +0.576%] | +0.276% [−0.173%, +0.673%] | −0.350% | PASS |
| Untextured | +0.758% [+0.469%, +1.056%] | +0.758% [+0.564%, +1.033%] | +0.679% | PASS |
| FullAuto | +0.438% [+0.106%, +0.684%] | +0.401% [+0.010%, +0.675%] | +0.325% | PASS |

绝对值如下，单位 µs。Mean 是各进程均值的平均，p50 / p95 分别是各进程分位数的平均，**不是合并全部帧后的分位数**。probe 记录宿主端到端帧间隔，不能将它命名为孤立 CPU 渲染耗时或 GPU frame time。

| 工作负载 | Mean，A0 → 候选 | p50，A0 → 候选 | p95，A0 → 候选 |
| --- | --- | --- | --- |
| FullOff | 292.155 → 294.216 | 272.038 → 274.975 | 381.000 → 381.881 |
| NoDraw | 262.833 → 263.259 | 245.238 → 245.906 | 338.881 → 337.600 |
| Untextured | 277.615 → 279.728 | 260.287 → 262.263 | 355.919 → 358.406 |
| FullAuto | 290.408 → 291.679 | 271.675 → 272.763 | 372.150 → 373.363 |

`FullOff` 的中位数在八个区块均为正变化，其中第 2 / 7 / 8 区块为 +2.700% / +1.489% / +2.585%，其余为 +0.055%–+0.630%。完整区间没有跨零，不能简单归为噪声；平均进程 p50 增加约 2.938 µs。`Untextured` 与 `FullAuto` 也有小幅正变化。它们通过的是预定非劣范围，不是严格的同速证明。

当前证据将成本边界限定为：普通 Mesh 常驻尺寸已恢复到低于 A0，新增七组预热分配用例为零，所测 GPU 图结构、历史纹理和 retained 存储未增加；legacy Morph 最短兼容调用的固定代价已单独登记。以上不能唯一解释整帧的微秒级差异，也不能把它归因于没有 Morph 的 helmet 的 legacy packing。此次没有进行指令级归因或完整上传 / queue-write 计数，后续优化应以该固定候选和全部原始样本为依据。

覆盖范围到此明确收口：正式门禁是该 Windows / DX12 / 硬件下的单视图静态 helmet；大场景增量同步和 Morph 另有 CPU 基准，Skin/Morph / TAA / Gaussian 另有功能与 GPU 诊断。双视图快慢刷新、关闭重开、失败提交及暂停积累验证了正确性，未做正式多视图吞吐量或显存驻留门禁。通用上传字节、精确 queue submit / copy 次数及 OS 显存驻留尚未直接测量，不能扩展为所有平台、所有场景或任意视图数量都无额外成本。素材详情预览 UI、原生多窗口与更深层的跨 backend 缓存 / 计算结果共享仍属后续阶段。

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

allocation probe 的完整断言集通过：其既有稳态零分配 workload 保持为零。预期非零分配仍被准确记录：两个 256-target Morph 压力 case 各分配/释放一次 2,048 B；首次 lazy Morph uniform materialization 分配一次 2,112 B，之后的 warm 路径为零。这轮捕获仅覆盖 A0 的既有断言，不能推断后来新增的 SceneFrame 或多视图路径也已通过分配验收。

**本次捕获期间存在其他 Cargo 编译进程，CPU 争用与负载不受控。** 因此这轮数据只证明基线程序可执行、结果可保存及已有分配断言通过；时间数值是初始诊断证据，不能用于严格的性能退化/非劣结论。最终候选已另行执行前文登记的 CPU / allocation 捕获、GPU 诊断及完整整帧配对；没有将本节受干扰的时序用于最终非劣判定。
