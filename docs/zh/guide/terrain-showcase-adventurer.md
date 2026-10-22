# Erika Archer 角色与连续动作

`terrain_showcase --play` 以 Mixamo 官方 Erika Archer 无弓版作为本机准备的游侠角色。显式 `--character PATH` 优先；未指定时，示例检查忽略目录 `.local-showcase/characters/erika-archer/Mixamo-locomotion.glb`，存在则使用 Erika，不存在则尝试加载本机另行准备的 CC0 Mudeater Traveler。角色模型均作为外部资产，不随 Git 源码分发；新检出工程需先按[地形展示场景](./terrain-showcase)中的脚本准备 Traveler，或通过 `--character PATH` 指定已有角色。Erika 的原始 FBX、纹理及可复用 GLB 仍需自行从官方取得并在本机准备。

六动作、衣靴接触合同及本地默认资源已在 `e90df260` / `18d0bd5e` 阶段接入。下文影片、48 项连续路线、58 项体验路线及用户三次移动起落，均属于该阶段的原速、按住 Shift 跑步版本，不能作为当前提速与按下切换的检查结果。当前默认目标为行走 1.75m/s、跑步 6.0m/s，混合林地图已导出并重新打开三个机位；本轮连续动作 **64 项**、移动碰撞 **39 项**、桥头/高落差/相机体验 **58 项**自动检查均通过。最新实际引擎录像、源树干接触及安全出生拒绝记录见 [混合林与角色移动节奏](./terrain-showcase-forest)，尚无新版系统键盘操作验收。素材保真、接触检查、连续画面与系统窗口操作分别记录，不据此宣称商业 3A 品质或 FPS 改善。

<video controls playsinline preload="metadata" src="/videos/terrain-erika-native-locomotion.mp4" style="width:100%"></video>

![Erika Archer 的 Myth 实际引擎画面](/images/terrain-erika-adventurer.png)

以上影片和图片是原速阶段的 Myth 引擎输出，不是 Mixamo 网页预览，也未展示当前 1.75/6.0m/s 的新节奏。历史影片覆盖一组连续动作，独立编码核对为 1600×900、30fps、382帧、12.733333秒，共 6,701,577 字节；另抽取 12 个解码帧与源 PNG 比较，最大单帧平均 RGB 误差为 2.4705/255。压缩影片用于对应版本的动作观感审查，细节仍可检查原始 PNG。

## 素材与本地准备

用户已登录 [Mixamo 官方服务](https://www.mixamo.com/#/?page=1&query=erika&type=Character)，取得同一 Erika 角色的 With Skin Idle、标准 Walk、标准 Run、Jump 和 Falling Idle FBX。官方模型具有 67 个骨骼、4 个蒙皮网格、20,526 个三角形，以及 7 张打包的 2K 颜色与法线纹理；兜帽、皮甲和靴子符合当前森林游侠方向，最终外观仍以 Myth 场景画面为准。

本机源文件位于 `E:/3dgs/output/myth-terrain-adventurer-20261018/mixamo-erika-source/`。本轮 Without Skin 下载缺少 BindPose，导入后的静止骨架与带模型文件不同，不能凭骨骼名称共享 Action。因此各动作使用 With Skin 文件，并核对静止姿态、绑定矩阵、单位与源帧率后再合并；不自动重建骨轴、不替换权重、不套用其他角色的动画。

`scripts/prepare-terrain-showcase-mixamo.py` 接受显式本机清单，不联网下载，也不生成缺失动作。清单记录真实文件哈希、骨架对象、动作名、源帧率、片段范围、根运动策略与步态测量；只接受完整三动作或完整六动作，不接受不完整起落组合。

```powershell
# 打印六动作模板；省略 --six-roles 可打印三动作模板。
python scripts/prepare-terrain-showcase-mixamo.py --example-manifest --six-roles

# 使用实际官方 FBX 填好本机清单，再检查文件和哈希。
python scripts/prepare-terrain-showcase-mixamo.py --manifest .local-showcase/mixamo-source.json --validate-manifest

# 本机稳定目录；初次调试可改用独立候选目录，验证后再安装。
python scripts/prepare-terrain-showcase-mixamo.py --manifest .local-showcase/mixamo-source.json --blender "E:/blender/blender.exe" --output-dir .local-showcase/characters/erika-archer
```

输出包含 GLB、`character-profile.json`、源清单、准备审计、哈希锁和可选 `foot-contact.json`。角色统一为米制、+Y 向上、+Z 朝前；源动作时长和局部起伏保留，不逐帧压低脚底。输入只读，现有不同输出会报错并保留。稳定目录一旦存在便参与默认选择，调试时可用 `--character` 显式指定独立候选。

[Adobe 官方 FAQ](https://helpx.adobe.com/creative-cloud/faq/mixamo-faq.html)确认 Mixamo 对 Adobe ID 免费。[许可说明](https://community.adobe.com/questions-696/mixamo-faq-licensing-royalties-ownership-eula-and-tos-589400?lang=en)区分游戏内使用、团队共享与原始资产分发：原始 FBX、纹理、素材清单和可复用派生 GLB 只保存在仓库外或忽略的 `.local-showcase/`，不随公开引擎源码分发。源码可保存准备工具和不包含素材的配置；实际渲染图与影片用于展示。

## 六动作与衔接

标准 Walk/Run 的根位移和完整周期分别对应约 **1.087757m/s** 行走、**4.415978m/s** 跑步；`character-profile.json` 的 `movement.walk_speed_mps`、`movement.run_speed_mps` 保留这些源测量参考，步幅也保持原值。当前控制器的体验目标由独立设置提供，默认为 **1.75m/s** 和 **6.0m/s**，可通过 `--walk-speed`、`--run-speed` 以 m/s 覆盖；参数须在 0.1–12m/s 内且跑速高于走速。

当前角色模式从走路开始，按一次左或右 **Shift** 切换走/跑，松开保持选择，再按一次切回。**R** 重置出生点时恢复走路；设置面板打开、失焦或角色输入失效时不接收此切换。自由飞行仍沿用按住 Shift 加速，不使用角色的持久步态选择。

地面动画按实际水平速度除以测量步幅推进，目标匀速时行走节奏约为源动作的 **1.609 倍**，跑步约为 **1.359 倍**。切换走跑共用实际播放相位，中途反复切换仍保留未退完的贡献，权重持续归一化；加速与碰撞期间依据实际已提交速度变化。起跳、空中与落地恢复仍保持各自原生 **1×** 时间，未随着地面提速压缩。下表是原始片段时长，地面循环的实际播放周期受当前速度影响。

| 运行时角色 | 官方源片段 | 原生时长（秒） |
| --- | --- | ---: |
| `idle` | Idle | 9.9333 |
| `walk` | Standard Walk | 1.2333 |
| `run` | Standard Run | 0.7333 |
| `jump_start` | Jump 起跳区间 | 0.2667 |
| `airborne` | Falling Idle | 0.7000 |
| `land` | Jump 接触及恢复区间 | 0.8667 |

起跳、接触和恢复区间来自本轮鞋底与骨盆采样推断，未冒充作者标注。Jump 的全局飞行包络也是对源数据的拟合；去除世界飞行后保留局部起伏，胶囊控制器独立负责位移与碰撞。配方使用 `animation.native_timing=true`，起跳与完整落地恢复按源时长播放；空中使用经循环检查的 Falling Idle。

临近接地时，独立碰撞世界只推进真实控制器的克隆，最多执行 8 个固定物理步、5 个流送事务，预估近期真实 `LANDED`。预测覆盖提前预热，并保留自己的驻留缓存；克隆结果不改写真身位置或事件，预测覆盖不可用时放弃本次预混。预测接近地面时，仅预混并保持 Land 的接触首帧；**真实 `LANDED` 发生后才播放完整 0.8667 秒恢复**。移动落地仍保留走跑贡献。

共享控制器将完整 `ground_snap` 限于已有支撑或竖直扫掠真实取得的支撑面，以保留坡面、台阶跟地；仍在空中时只允许 skin 级额外接触容差，继续依靠真实竖直扫掠落地。原速阶段对应 `myth_app` 定向检查 15 项通过，包括慢降不提前落地、实际触地、坡面、台阶及事务恢复；本轮包含安全出生点碰撞包装层修复的定向检查为 16 项通过。当前速度的三种显示步长连续路线另有 64 项通过，见混合林记录；下文保留原速历史数据。

碰撞覆盖尚未就绪时，真实运动事务、角色放置、相机和动画时间一起保持。跳跃初速为 5.4 m/s，重力为 18 m/s²。显示位置使用正常固定步插值，不能把上一物理步到接触帧的插值滞后误称为动画自身的鞋底间隙。

## 素材保真与接触边界

当前六动作 GLB 的 SHA-256 为 `780b55cffaeea4ad8618765563de24b27efdb55ef8ed4fdb7ba155fd6e9240b9`。v1 与增加衣靴合同的 v2 GLB 字节相同，因此每动作 22 个保留时刻、全部导出蒙皮顶点的源文件对照同样适用，最大误差约 **0.0627 mm**。该结果只扣除配方声明的归一化与根运动处理，不用逐帧骨盆 Y 对齐掩盖动作差异；离线保真不等于运行时接触通过。

足底合同绑定最终 GLB 哈希及实际衣靴蒙皮点。正常动画更新后，以实际骨骼矩阵和 inverse bind 计算接触范围，仅对独立模型根节点作有界竖直视觉修正，最多抬升 18cm；不再推进动画，不修改胶囊、相机、地图或碰撞覆盖。它不是逐脚 IK，也不保证任意坡面双脚贴合或无滑步。

合法坡面的平面外推不再作为致命错误。此前 `normal.y=0.7972`（约 37°）的正常跑步姿态便可触发 `contact requires ... lift`：独立求值原始 Run 在 0.5 秒、朝向 +X、法线 `[0.6037153, 0.7972, 0]` 时，仅真实脚趾顶点就需要约 0.521m 的整身竖直修正，超过旧版 0.5m 错误阈值。这不表示模型损坏，也不是实际地形穿透量；局部无限平面和整身抬升不能保证跨坡步幅的双脚贴合。

当前保留 18cm 上限，需求超限时记录 `fit=limited-support-plane`、`required_offset`、`limited` 和 `unresolved_plane_clearance_m`，继续正常物理与动画。剩余平面间隙不足不会计为贴地通过；模型哈希、骨骼绑定、变换及非有限数值仍严格检查。以下专用入口使用真实引擎输入，覆盖河谷两侧坡面、30/60/120Hz、走跑转向和起落，并逐帧比较视觉修正前后的控制器、全部本地骨骼 TRS 及真实 mixer/action 时钟；不是系统键盘或逐脚 IK 验收：

```powershell
$map = "D:/myth/output/maps/CedarCrossing/CedarCrossing.mythscene"
cargo run --release --example terrain_showcase --features terrain,scene-io -- --map $map --slope-capture --headless --output .local-showcase/slope-contact
```

2026-10-19 使用用户实际的 `target/release/examples/terrain_showcase.exe` 验证：原地图与 `CedarCrossingMixedForestV2` 的最终坡面路线均为 **39/39 项通过、6,098 帧、78 张图**，各有 31 个 Ready/Grounded 帧实际超过旧 0.5m 阈值，最大需求为 0.596679m。两侧自然坡面初始候选位于 `[178,270]` 与 `[366,322]`，随后只使用正常输入。逐帧核对控制器、67 个骨骼本地 TRS 和全部真实 mixer/action 状态均不被视觉完成阶段改变；从首个修正前模型节点 Y 独立测得实际最大抬升为 0.180000007m，未只依赖日志中的 offset 数值。

最终记录位于本机 `E:/3dgs/output/myth-terrain-contact-20261019/original-slope-v3/` 与 `mixed-forest-slope/`，各有 `slope-validation.json`、实际引擎 PNG 及 `actual-wrapper-audit.json`。同次原地图桥面连续回归 `original-flat-locomotion/locomotion-validation.json` **64/64 项通过**，共 3,758 帧、400 张图；Ready 平地帧没有 `limited`，原严格接触、走跑切换与起落判据继续生效。两张输入地图哈希保持不变。以上为离屏引擎输入检查，不是新一轮系统键盘操作、FPS 测量或陡坡逐脚贴合验收。

接触检查将真实动画鞋底与正常插值位置分开记录，按物理 feet 参照平面检查 **35mm** 范围，并明确允许现有一固定步的渲染插值延迟。该参照本身包含胶囊 skin 和接触余量形成的约 16mm 离地间隔，不能称为独立测得的几何地板。旧 v2 的 42 项基础检查曾遗漏鞋底悬空和提前吸地，最终结果使用补齐接触检查并修复后的实际引擎重跑。

## 原速版本的实际引擎验证（2026-10-18）

本节为 `e90df260` / `18d0bd5e` 阶段记录，使用约 1.087757/4.415978m/s 的原速目标，当时按住 Shift 跑、释放恢复走路。48/58 项通过不代表当前 1.75/6.0m/s、Shift 按下切换或新混合林动态路线已经验证。

最终连续路线报告为本机 `E:/3dgs/output/myth-terrain-adventurer-20261018/erika-locomotion-v5/locomotion-validation.json`：**48 项检查通过，0 失败，0 跳过**，共 3,398 个显示帧和 399 张实际 GPU 回读图。路线分别使用 60、30、120Hz 显示步长，物理固定 60Hz；每组只在开始前重置，持续经过走跑、Shift 反转、移动跳跃、落地续走和停下。

三组下降预测均无 Pending，也未制造真实落地事件。预测误差与接触范围如下；误差为实际接地时间减去上一有效预测：

| 显示频率 | 最终预测误差（ms） | 接触帧动画鞋底距渲染放置平面（mm） | 接触帧渲染位置落后物理 feet（mm） | 插值恢复所需显示帧 |
| --- | ---: | ---: | ---: | ---: |
| 60Hz | 0.000 | 约 1.0004 | 约 90 | 1 |
| 30Hz | +16.667 | 约 1.0004 | 约 0 | 0 |
| 120Hz | −8.333 | 约 1.0004 | 约 90 | 2 |

60/120Hz 接触帧中，相对当前物理 feet 的总可见间隙仍约 91mm，其中约 90mm 来自正常一固定步的显示插值，随后在表内帧数内恢复；不能把约 1mm 的动画自身间隙表述为接触帧已经完全贴住物理位置。此前约 255mm 的空中提前吸地突变已由共享控制器修复，实际下落保留到竖直扫掠接地。当前衣靴检查覆盖明确路线，仍不是逐脚 IK、锁脚或任意地形接触验收。

预测会增加查询成本，本次下降显示帧平均约 **5ms**，另有独立驻留预热；这是功能检查中的成本记录，不是性能优化或 FPS 提升证明。正式性能仍应使用无回读、无诊断写盘的原生窗口测量。

额外体验报告为本机 `E:/3dgs/output/myth-terrain-adventurer-20261018/erika-experience-v5/play-validation.json`：**58 项检查通过，0 失败，0 跳过**，共 3,878 个显示帧、61 张实际引擎图。该次运行未指定 `--character`，报告确认使用本机默认目录的 Erika。路线覆盖两侧桥头的可变帧时间、桥面跳跃、落地预混期间转向、30m 下落、70m 终速下落，以及第三人称相机避障。

转向路线在真实 Airborne 且已开始落地预混后由 W 切换至 D，空中右向速度达到 0.0869722m/s；接触后约 400ms 内实际右移 0.3167114m。起跳、完整原生落地恢复、接触与移动接管均通过对应检查，预测没有锁住真实运动方向。

两组高落差的最终接地预测误差均为 0。接触帧的动画鞋底局部间隙约为 2.99mm、2.98mm；渲染位置仍分别落后物理 feet 约 353.67mm、233.69mm，并在一显示帧内恢复。这是高速下落时正常固定步插值的显示滞后，不能表述为高落差接触帧已全贴地，也不能把局部鞋底检查称为任意地形双脚 IK。

## 原速版本的原生窗口操作

用户当时在普通 `--play --record-controls` 窗口中实际长按 W、Shift+W 并按 Space，使用本地默认 Erika；原版本按住 Shift 跑，不能把持续按键记录称为当前切换模式的操作验证。原始记录共 22 条，其中 17 条来自该次用户操作；较早的 5 条工具短点按保留在源记录中，不计为持续移动证据。报告为本机 `E:/3dgs/output/myth-terrain-adventurer-20261018/erika-native-operations-v5/native-operation-review.json`，记录原始输入文件的 SHA-256。

实际观察到 3 次移动起跳和 3 次落地，最终恢复 Grounded，模型与碰撞无错误。行走起跳时的水平速度为 **1.0877552m/s**；Shift+W 持续 **2.1649298秒**，水平移动 **8.4167175米**，含加速阶段的平均速度为 **3.8877554m/s**。这是该区间平均值，不是峰值 4.415978m/s 的实测证明。操作完成后只关闭本次新开的验证窗口。

这证明原速版本的默认角色接收了系统输入并完成对应位移、起跳与落地，未通过引擎注入按键替代用户操作。它未检查当前 1.75/6.0m/s 设置的系统窗口操作。边沿日志不记录每一帧姿态，连续动画保真和接触仍使用对应阶段的 GPU 画面与数值检查；这次有限操作不是长期试玩、任意地形接触、FPS 基准或用户对动作自然度的视觉验收。

## 重跑引擎与操作验证

以下命令使用已导出的混合林 V2 与当前默认目标速度，输出到新目录；自动路线通过一次 Shift 按下选择步态，释放后继续保持。若仅对照原速度，可显式加 `--walk-speed 1.087757 --run-speed 4.415978`；完整复现本页历史数字仍需对应 `18d0bd5e` 代码、旧地图与原按住逻辑。混合林的独立结果见 [混合林与角色移动节奏](./terrain-showcase-forest)。

```powershell
$character = ".local-showcase/characters/erika-archer/Mixamo-locomotion.glb"
$map = "D:/myth/output/maps/CedarCrossingMixedForestV2/CedarCrossing.mythscene"

# 三组连续走跑、Shift按下切换、移动跳跃与落地续走；显示30/60/120Hz。
cargo run --release --example terrain_showcase --features terrain,scene-io,rdg_bench_support -- --map $map --character $character --locomotion-capture --headless --output .local-showcase/erika-current-locomotion

# 仅地面连续影片：1280×720，60Hz更新，每两帧回读，按30fps检查。
cargo run --release --example terrain_showcase --features terrain,scene-io,rdg_bench_support -- --map $map --character $character --gait-review-capture --headless --output .local-showcase/erika-current-gait-review

# 额外桥头、转向、30m/70m下落和相机路线；同时验证本机默认角色选择。
cargo run --release --example terrain_showcase --features terrain,scene-io,rdg_bench_support -- --map $map --experience-capture --headless --output .local-showcase/erika-current-experience

# 系统键盘操作；不注入输入，只记录实际按键边沿和起落事件。
cargo run --release --example terrain_showcase --features terrain,scene-io -- --map $map --character $character --play --record-controls --output .local-showcase/erika-current-operations
```

自动路线使用 Myth Input 注入按键，阶段之间保持持续输入，每个显示帧只推进一次正常引擎更新。`--locomotion-capture` 检查连续走跑、移动起落和缺页保持，`--gait-review-capture` 仅覆盖地面动作。两者都需要查看连续画面及独立姿态对照，不能以关节变化或碰撞检查数量认定动作自然，也不能代替系统窗口操作。

当前三条自动路线的结果集中在混合林记录，尚未重做新版系统键盘操作。用户对动作自然度的视觉验收仍需新连续影片和操作观察，这些检查不代表长期试玩、所有地形组合或商业品质验收。`--record-controls` 的骨骼快照发生在正常动画更新前，不冒充同帧动画采样。诊断写盘和 GPU 回读区间不进入 FPS 样本；历史 Mudeater 配置测量仍见 [画面设置与帧率观察](./terrain-showcase-settings)。

## 既有素材与历史诊断

Traveler 与 KayKit 的本机准备方法见 [地形展示场景](./terrain-showcase)。用户提供的本机 Soldier 只作声明处理后的兼容 fixture：旧六动作候选因骨轴构建和逐帧压地导致异常，未通过画面验收，旧 27/27 不能证明动作保真。修复后 `scripts/prepare-terrain-showcase-soldier.py --native-only` 仅使用源 Idle/Walk/Run，但仍归一化权重并移除整体髋部的水平位移及横摆，不是绝对原样保留；不包含起落动画，输出仍须在仓库外或忽略目录中。

Soldier 的独立采样对照为每动作 241 个相位、49 个关节、7,434 个源顶点，明确扣除声明的整体水平平移等处理并归一化源权重后，最大蒙皮误差约 0.2125mm；原始 52 个异常权重顶点及其约 27.57mm 差异另存，不冒称未经处理的源文件零差异。历史资料位于本机 `motion-audit/native-vs-soldier-native-preserved-normalized-source.json` 与 `native-gait-review-final/gait-review.json`，后者仅有三动作 6 项基础检查和 11.5 秒影片，不属于当前 Erika 或最终操作验收。

<details>
<summary>查看历史 Soldier 地面动作影片</summary>

<video controls playsinline preload="metadata" src="/videos/terrain-soldier-native-gait.mp4" style="width:100%"></video>

历史影片为 1280×720、30fps、345帧；保留作导入诊断，未获用户对角色美术或动作自然度的验收。

</details>

## 可选 Sintel 角色制作配方

`scripts/prepare-terrain-showcase-sintel.py` 保留另一套可复现的角色候选：Blender Foundation / Durian 团队的 Sintel 制作模型（CC BY 3.0），结合 Jonathan Buresh 等人的 Sintel The Game 纹理与静止骨架（游戏适配按 MIT 发布，保留原角色署名），以及 Quaternius / Gonzalo Furnier 的 Universal Animation Library 动作（CC0）。来源、准备修改和完整许可随输出包保存；脚本中的 URL 与 SHA-256 锁定具体输入。

使用 **Blender 5.2.1**，从仓库根目录准备到独立的本机目录，再显式指定角色：

```powershell
python scripts/prepare-terrain-showcase-sintel.py --blender "E:/blender/blender.exe" --output-dir .local-showcase/characters/sintel-adventurer

cargo run --release --example terrain_showcase --features terrain,scene-io -- --map "D:/myth/output/maps/CedarCrossingMixedForestV2/CedarCrossing.mythscene" --play --character .local-showcase/characters/sintel-adventurer/Sintel-adventurer.glb
```

这套配方不参与默认角色选择。输出共 **9 个文件**：GLB、`character-profile.json`、`foot-contact.json`、`preparation-audit.json`、`asset-lock.json`、README 及三份许可文本。最终 GLB 为 19,078,404 字节，SHA-256 为 `cb8d5f2b383ff63d7f10e774ec7d384f32b191b8ddc1223b94f1b27bf769d0e4`；接触合同从该 GLB 的实际蒙皮访问器提取 **54 个支撑点**，记录 51 个骨骼的顺序与绑定信息。脚本校验来源与最终模型哈希，并保留已有的不同输出。已有离线来源可用 `--source-dir` 和 `--animation-archive` 指定，校验相同。

以下为 2026-10-18 留存的可选候选预览，不代表当前默认角色或当前速度、地图、接触与动作自然度的验收结果；重新使用时仍需检查实际引擎中的连续动作和操作。

![可选 Sintel 候选静态预览](/images/terrain-sintel-adventurer.png)

![可选 Sintel 候选跑步预览](/images/terrain-sintel-running.png)
