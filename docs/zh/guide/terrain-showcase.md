# Cedar Crossing 地形展示场景

`terrain_showcase` 是一张 512 × 512 米的杉林河谷：四层实拍地表、山脊、蜿蜒河床、林间道路、分块砌石拱桥，以及独立流送的树木、苔石、草丛和蕨类。它使用真实 Heightfield、P6 内容流送和 P8 线性内容，支持在场景中自由飞行、观察加载与卸载。

当前作者侧新增两种成熟杉树和一种宽冠阔叶树，与保留的幼杉组成四树形混合林，维持原种植位置与株数；角色默认目标速度改为行走 1.75m/s、跑步 6.0m/s，Shift 改为按一次切换走/跑。独立地图 `CedarCrossingMixedForestV2` 已导出并完成直接重新打开的三机位检查；新速度、切换与连续起落的 64 项自动检查、移动碰撞的 39 项、桥头/高落差/相机体验的 58 项均通过。同机位新旧图、新录像、源内容核对和准备方法见 [混合林与角色移动节奏](./terrain-showcase-forest)。自动输入不代表新版系统键盘操作验收，本页历史检查不能代替本轮结果。

场景以写实地图展示为目标。第三方照片与几何经过离线处理，镜头构图、材质、曝光与轮廓以引擎的实际输出检查；“3A”是美术方向，不是未经人工验收的质量等级。当前源颜色、接触遮蔽、法线坐标架和地被衔接的同机位证据见 [真实感修正记录](./terrain-showcase-realism)；[首轮打磨记录](./terrain-showcase-polish) 保留此前结果与历史数据。大世界规模、驻留预算和性能结论见 [P9 验证记录](../architecture/terrain-p9-validation)。

![Cedar Crossing 新版混合林实际引擎截图](/images/terrain-forest-after.png)

预览为 Myth 的 Release 构建在 1600 × 900 分辨率下直接输出的原始画面。地表纹理、杉树、苔石、草丛、蕨类和 HDR 天空来自下列 CC0 素材；地形高度、河道、道路、桥梁几何、内容分布及光照由本示例生成。完整源素材由锁定清单下载到独立缓存。

## 打开已有原生地图

已有完整地图包时，`terrain_showcase` 可以直接读取 `.mythscene`，也可用于预览编辑器保存后的地图：

```powershell
cargo run --release --example terrain_showcase --features terrain,scene-io -- --map "D:/myth/output/maps/CedarCrossingMixedForestV2/CedarCrossing.mythscene"
```

此模式从地图及其相对引用加载资源，不需要 `--assets`、原始素材缓存或重新准备 Blender 素材，也不改写输入地图及资源。它不运行整张示例的程序生成；下文所述的已知旧包桥头兼容会单独派生地形缓存。移动或分享时需要保留完整地图目录，本轮为 `CedarCrossingMixedForestV2`，不能只复制 `.mythscene`。默认保留文件中的相机、材质、灯光、环境和标准效果设置；`--no-ssao` 可显式关闭本次预览的 SSAO，其他选项见 [画面设置与帧率观察](./terrain-showcase-settings)。

右键拖动视角，`W/A/S/D` 飞行，`Q/E` 降低/抬高，按住 `Shift` 加速。机位按文件中的活动相机在前、其余相机按文档节点顺序排列；`1/2/3` 切换前三个机位，`--camera N` 以从零开始的同一顺序选择起始机位。当前 Cedar Crossing 地图包的顺序为主镜头、沿河镜头、山谷俯瞰镜头；编辑文件的活动相机和节点顺序后，示例会使用编辑后的顺序。

```powershell
# 离屏：1600 × 900，从选定的起始机位依次捕获地图内机位，完成后退出。
cargo run --release --example terrain_showcase --features terrain,scene-io -- --map "D:/myth/output/maps/CedarCrossingMixedForestV2/CedarCrossing.mythscene" --headless --output .local-showcase/map-showcase-captures

# 原生窗口：依次捕获地图内机位，完成后退出。
cargo run --release --example terrain_showcase --features terrain,scene-io -- --map "D:/myth/output/maps/CedarCrossingMixedForestV2/CedarCrossing.mythscene" --capture --output .local-showcase/map-showcase-native
```

捕获结果为指定输出目录中的 PNG 和 `showcase.json`，记录实际相机和地形流送状态；可附加 `rdg_bench_support` feature 记录 GPU 时间。使用独立输出目录保存不同预览结果。此模式不会重新写出源快照或地形 Cook 数据。`--map` 和 `--export-map` 互斥：前者读取已有地图，后者按下文从程序生成场景导出新地图。

示例宿主仍为透视相机添加自身的空气透视，并使用当前相机的实际近裁面重建距离；正交相机跳过该效果。这一 pass 不属于地图内保存的标准效果，编辑器打开同一文件时远山雾感仍可能不同。

以下为首次原生地图接入的历史验证，早于桥头兼容缓存和本轮角色体验改动。2026-10-18 的 Release `--map` 验证完成离屏与跨盘副本的原生窗口三机位捕获，并以退出码 0 结束；回读尺寸分别为 1600 × 900 和 2000 × 1125。各机位 HF、P6、P8 均达到 settled 且无错误，P6 最终累计加载 798 页、卸载 183 页；P8 加载 7 页，本路线未触发其卸载。传入不存在的 `--assets` 路径仍成功，输出仅有 PNG 和 JSON，当时没有重建地形；原交付包 2,472 个文件的路径、长度与 SHA256 均保持不变。

独立编辑副本验证了 52° 视场、0.35 米近裁面、相机 roll、平移父节点后的世界位置及活动相机顺序，并完成恢复 0.1 米近裁面的透视相机与文件内关闭 SSAO 的加载检查。正交机位能够加载和捕获，实图中的 HDR 天空投影仍有拉伸，未通过视觉验收；本次交付地图的三个机位均为透视相机。原有程序生成路径也完成了三机位捕获，其活动地形页和植被提交数量与直接加载地图一致。证据位于 `E:/3dgs/output/myth-terrain-showcase-map-load-20261018` 的 `validation-summary.json`、`edited-map-validation.json` 和 `generated-compatibility-validation.json`。这些结果覆盖实际加载与自动捕获，不代表手工飞行、新的 P9 规模验证或美术质量验收。

### 移动时内容连续性验证

此前相机移动改变加载范围时，对应的草、岩石等内容流会先撤销整批可绘制内容，再等待范围内所有新页完成加载。已有数据仍在内存中，画面却暂时不画它们，因而出现移动时成片消失、重新出现的闪烁。修复后继续绘制已驻留且仍在范围内的数据，新页验证就绪后逐页加入；旧交互快照仍会失效，超出范围的内容仍会卸载，驻留和内存预算继续生效。

```powershell
cargo run --release --example terrain_showcase --features terrain,scene-io -- --motion-capture --headless --map "D:/myth/output/maps/CedarCrossing/CedarCrossing.mythscene" --output .local-showcase/map-motion
```

该模式等待初始流送稳定后，通过引擎的 Input 接口依次按住 `W/D/S/A` 各 90 帧，复用交互示例的同一套相机更新和渲染流程。它不操作系统键鼠，也不等同于手工漫游。输出的 `showcase-motion.json` 逐帧记录高度场、植被和线性内容三条流送路径的状态、相邻帧可见对象 ID 的交集及异常；定期与异常帧保留为 `motion-*.png`，便于核对草石是否整批消失。回读过程会等待 GPU，结果用于验证移动时内容连续性，不作为帧率基准；静态三机位记录不能替代这一检查。

2026-10-18 的同地图、同机位、同输入 Release 对照运行均完成 360 帧。旧实现有 97 帧出现整组内容消失；修复后为 0 帧，对象位置未漂移。同一输入帧的原始截图 `baseline/motion-00015.png` 与 `candidate/motion-00015.png` 显示草丛由整片缺失恢复为持续绘制。此前在旧代码上失败的驻留连续性回归用例修复后通过，完整内容流送测试共 6 项通过；修复版原生窗口的三个透视机位也均达到 HF/P6/P8 settled 且无错误。证据位于 `E:/3dgs/output/myth-terrain-content-motion-20261018`；本轮没有调整素材、地图、抗锯齿参数或绘制距离来掩盖闪烁，也不作为大世界性能或远处物体淡入淡出的验收。

## 角色行走与碰撞

直接以角色模式打开 Cedar Crossing：

```powershell
cargo run --release --example terrain_showcase --features terrain,scene-io -- --map "D:/myth/output/maps/CedarCrossingMixedForestV2/CedarCrossing.mythscene" --play
```

单独使用 `--map` 仍从飞行预览开始，`Tab` 可进入或退出角色模式。角色从西侧引桥出生，使用 `W/A/S/D` 移动、`Space` 跳跃、右键拖动视角。默认选择走路，按一次左或右 `Shift` 切换走/跑，松开保持，再按一次切回；`R` 重新寻找初始西侧引桥的安全落脚点，同时恢复走路。飞行模式的 Shift 仍为按住加速。左上角 HUD 显示 `Grounded`、`Airborne` 或碰撞加载、不可用状态；系统窗口标题只在角色与飞行模式切换时变化。角色移动所需的碰撞数据尚未就绪时，保留移动事务之前的控制器状态，跳跃请求保留到可执行的帧；查询失败时安全暂停并显示错误，可等待重试或按 `R` 重置。

按 **F1** 打开画面设置，使用可点击的质量、抗锯齿、阴影、SSAO、SSR、SSGI、Bloom、距离雾等选项观察差异。面板打开期间屏蔽移动、跳跃、重置、视角与模式切换输入，世界模拟仍继续。命令行配置、JSON 保存和真实墙钟 FPS/GPU 时间的区别见 [画面设置与帧率观察](./terrain-showcase-settings)。

### 人类角色素材与动作

显式 `--character PATH` 优先于本地默认角色。未指定时，示例先检查忽略目录 `.local-showcase/characters/erika-archer/Mixamo-locomotion.glb`；存在则使用本机准备的 Erika Archer，不存在则尝试加载本机准备的 `examples/assets/characters/mudeater-traveler/Traveler-locomotion.glb`。这些角色模型均作为外部资产，不随 Git 源码分发。新检出工程需要先按下文准备 Traveler，或通过 `--character PATH` 指定已有角色；飞行预览不需要角色资产。本机 Erika 完整包已安装；`e90df260` / `18d0bd5e` 原速阶段的连续路线 48 项与体验路线 58 项均通过，用户也完成过 W、Shift+W 和三次移动起落。上述数字、影片及系统操作属于约 1.087757/4.415978m/s 的历史版本，不能作为当前 1.75/6.0m/s 的验证。接入、历史证据与边界见 [Erika Archer 角色与连续动作](./terrain-showcase-adventurer)，新配置见 [混合林与角色移动节奏](./terrain-showcase-forest)。

按需准备的 Traveler 模型具有正常人体比例、布料、皮肤与行囊纹理，来自 CDmir 与 TinyWorlds 为 Kelgar 制作的 [Mudeater Animated](https://opengameart.org/content/mudeater-animated)，跑步和跳跃动作来自 Quaternius 的 [Universal Animation Library Standard](https://opengameart.org/content/universal-animation-library)，保留 Gonzalo Furnier 的动作贡献署名。两套来源均按 CC0 分发，准备脚本在本机输出目录保存许可证、来源与哈希清单。本地 Soldier 仅作动作导入测试，不是游侠美术交付；其旧六动作候选已因画面异常被否决，修复后的原生三动作证据也不属于 Erika。

以下参数与动作表描述本机准备后的 Traveler GLB：内嵌纹理和动画，包含五个蒙皮网格、59 个关节及 4,272 个三角形；准备阶段按 1.8 米身高归一化，运行缩放为 1.0，使用 +Y 向上、+Z 朝前、站立脚底 Y=0 的约定。它是较早期的游戏素材，赤脚和人物细节仍不符合最终写实游侠目标。

| 运行时动画 | 用途 |
| --- | --- |
| `Idle` | 站立 |
| `Walking_A` | 行走 |
| `Running_A` | 跑步 |
| `Jump_Start` | 起跳与身体伸展 |
| `Jump_Idle` | 空中与下落姿态 |
| `Jump_Land` | 落地恢复 |

这些 Traveler 动作经过离线骨架重定向、FK 烘焙与脚底高度修正，并去除根节点的水平及跳跃位移；运行时的位移只由胶囊控制器和真实碰撞决定。Traveler 配方保留原有参考速度，当前示例的独立目标设置统一默认为行走 **1.75m/s**、跑步 **6.0m/s**，可用 `--walk-speed`、`--run-speed` 以 m/s 覆盖。重力仍为 18m/s²，跳跃初速为 5.4m/s。物理使用 60Hz 固定步长，显示位置沿固定步状态插值，朝向平滑追随实际移动方向。走跑共享步态相位，依据角色配置的步幅和实际速度调整地面节奏，旧角色缺少实测步幅时使用兼容估算；六个动作保持连续且归一化的权重，中途反复切换也保留尚未退完的贡献。Erika 的起跳、空中与落地保留原生 1× 时间，不随地面提速改变。起跳和落地为单次动作，移动落地同时保留走跑贡献。碰撞加载暂停时保留骨骼时间，恢复后继续。这些处理不代替碰撞判定，也不包含运行时脚部 IK。

Traveler 模型需在本机按需准备，默认输出到被 Git 忽略的 `examples/assets/characters/mudeater-traveler/`。脚本的 `--output-dir PATH` 可指定仓库外目录，运行时再用 `--character PATH/Traveler-locomotion.glb` 加载。准备流程需要固定版本的 Blender 5.2.1 LTS：

```powershell
python scripts/prepare-terrain-showcase-traveler.py --blender "<Blender 5.2.1 executable>"
```

脚本验证两个固定哈希的上游文件，执行重定向和导出，并检查派生 GLB 的哈希。同目录 `character-profile.json` 记录名称、缩放、身高、六个动作与骨架检查值；完整配方见 `asset-lock.json` 和 `preparation-audit.json`。匹配的现有产物会复用，冲突文件不会被静默覆盖。

可用 `--character PATH` 指定其他 GLB。同目录 `character-profile.json` 可映射站立、行走、跑步、起跳、空中、落地六种动作；未配置时使用上表名称。至少需要前三种，跳跃三种均存在时启用完整空中与落地表现。自定义资源须满足朝向、脚底和原地动作约定，可用配置的 `scale` 指定缩放；`movement.walk_speed_mps`、`movement.run_speed_mps` 及步幅保存实测原生步态参考，体验目标速度由前述 CLI 独立设置。Erika 源参考约 1.087757/4.415978m/s，在当前目标下地面行走、跑步节奏约为源动作的 1.609/1.359 倍。示例不会在运行时自动重定向任意骨架。本地 Soldier 由 `scripts/prepare-terrain-showcase-soldier.py --native-only` 准备到忽略的 `.local-showcase/` 或仓库外，只保留源 `Idle/Walk/Run`，不能用于起落动画验收。Erika 的复现须使用自己从官方取得的 FBX，通过 `scripts/prepare-terrain-showcase-mixamo.py` 准备到本地默认目录或独立候选目录；这些模型及动作不随源码分发。旧 KayKit 骑士也可按需准备后作为独立素材加载；默认输出目录 `examples/assets/characters/kaykit-knight/` 同样被 Git 忽略：

```powershell
python scripts/prepare-terrain-showcase-character.py
cargo run --release --example terrain_showcase --features terrain,scene-io -- --map "D:/myth/output/maps/CedarCrossing/CedarCrossing.mythscene" --play --character examples/assets/characters/kaykit-knight/Knight-locomotion.glb
```

骑士来自 [Kay Lousberg 的 KayKit Adventurers](https://kaylousberg.itch.io/kaykit-adventurers)，采用 CC0 许可；其三动作准备脚本仍为 `scripts/prepare-terrain-showcase-character.py`，保留原角色缩放，缺少独立跳跃姿态。角色与交互仍由示例宿主管理，打开、行走和自动验证不会把角色写入原生地图包。

### 碰撞与第三人称相机

碰撞单独加载 LOD0 地形，不受画面远近 LOD 或可见页卸载控制；桥面使用独立 P8 数据。Cedar Crossing 的四个桥梁显示批次显式注册其实际三角形，因此石栏和桥体也参与阻挡；P6 岩石使用运行原型的实际三角形。旧地图树木保留 `tree-0` 简化树干盒，新混合林将明确的 `tree-{variant}-trunk` 活干分件注册为实际运行几何三角形，不把树冠包围盒当成实心；被划入该分件的木质枝条同样参与。其余叶卡、未注册木质分件、草丛和水面不自动阻挡角色。水体尚无游泳或浮力，角色可落到河床地形。缺少所需地形、P8 或障碍物数据时暂停移动事务，不把未知区域当成空气。

第三人称相机使用半径 0.20 米的球形探测，并保留 0.04 米接触余量，独立验证角色眼点到期望相机位置的完整覆盖。遇到地形、桥体、栏杆、岩石或已注册树干时立即缩短镜头距离，障碍解除后按时间平滑恢复。相机碰撞页尚未就绪时保持上一份已验证的镜头；首次尚无有效镜头时从角色眼点安全回退。相机的未知覆盖不会回滚、重定位或暂停已经可以执行的角色移动。树叶和草丛仍不属于相机障碍，水面也不阻挡相机。

### 桥头闪烁与旧地图包兼容

桥两端还有一种独立于内容页消失的闪烁：旧 authoring 的引桥道路带圆形整形端帽，向桥面内部延伸，并把 Heightfield 顶点整平到与 P8 桥面相同的 13.4 米。两套表面共面产生深度竞争，抗锯齿或窗口标题更新不是这处几何重叠的修复方法。当前生成流程把引桥内端设为 13.32 米，在 13.4 米桥面下留出 8 厘米净空，同时保留河床与地形覆盖。

原始交付包仍保留其 2,472 个文件。`terrain_showcase --map` 仅对已知旧包启用兼容派生：同时校验 `.mythscene`、源高度场、运行高度场和完整编辑快照这四项 SHA256，匹配后从完整编辑快照重建新的 HF、P6、P8，写入 `--output/bridge-clearance-cache`。完成源几何净空检查后，只替换本次加载的内存地形引用，不写回输入包。保持相同 `--output` 可复用经过哈希与来源检查的缓存；缓存必须位于原地图目录之外。

未知或编辑过主文件的地图按自身数据加载，不套用这组桥头坐标修改。若主文件仍匹配旧包、但所依赖的源文件或编辑快照发生变化，则拒绝自动派生，避免覆盖或错误解释手工编辑。兼容缓存依赖原包的资源，不能单独当作可移植地图分发。

此兼容属于 `terrain_showcase` 宿主，不会改变编辑器打开原始旧包时的几何。需要让编辑器也显示修正后的桥头，应使用当前程序生成流程向新目录 [导出原生地图](#导出原生地图)，再打开新包；原目录中的手工数据继续保留。

### 角色自动验证

```powershell
# 离屏：复用角色输入和更新路径，记录碰撞行为与原始截图。
cargo run --release --example terrain_showcase --features terrain,scene-io -- --map "D:/myth/output/maps/CedarCrossing/CedarCrossing.mythscene" --play-capture --headless --output .local-showcase/player-captures

# 原生窗口：有限的行走、跑步、跳跃和落地捕获，完成后自动退出。
cargo run --release --example terrain_showcase --features terrain,scene-io -- --map "D:/myth/output/maps/CedarCrossing/CedarCrossing.mythscene" --play-native-capture --output .local-showcase/player-native
```

两种模式都通过引擎 Input 接口注入按键，经过实际角色控制、碰撞查询和渲染流程；它们不发送系统键鼠，也不等于人工操作验收。离屏结果保存在 `play-validation.json` 和 `play-*.png`，原生窗口结果保存在 `native-play-validation.json` 和 `native-player-*.png`。报告记录位置、接触、加载暂停、跳跃落地、动画播放状态及实际关节姿态变化；原生模式使用窗口的真实帧时间，不能把显示帧数当成固定模拟时长。普通 `--capture` 仍用于地图内相机，角色应使用这里的专用选项。运行报告中的检查结果用于对应路线的验收，不代表整张地图或所有碰撞行为已经通过验证。

### 相机与桥头阶段验证（be47135a，2026-10-18）

本节属于新的连续动作混合之前的记录，使用 Mudeater Traveler，不作为本轮 Erika 的验证结果；当前接入和动作证据见 [Erika Archer 角色与连续动作](./terrain-showcase-adventurer)。

专项验证使用实际地图、真实碰撞源和 GPU 原始截图；完整路线仍单独执行：

```powershell
# 桥头固定/交替帧时、起跳、30m/70m坠落、桥下相机阻挡与恢复。
cargo run --release --example terrain_showcase --features terrain,scene-io,rdg_bench_support -- --map "D:/myth/output/maps/CedarCrossing/CedarCrossing.mythscene" --experience-capture --headless --output .local-showcase/experience

# 原生窗口同机位四组配置，每组预热后测量10秒，再验证菜单与恢复操作。
cargo run --release --example terrain_showcase --features terrain,scene-io,rdg_bench_support -- --map "D:/myth/output/maps/CedarCrossing/CedarCrossing.mythscene" --experience-native-capture --output .local-showcase/experience-native
```

本轮 Release 离屏专项为 3,572 帧、32 项检查全部通过；完整行走路线为 3,573 帧、29 项检查全部通过。六个桥头静止点与两个交替使用 100ms/120Hz 的桥头点均稳定；后两个点预热后的 Pending、额外加载与取消请求全部为零。旧候选在同一变帧率检查中各有 50 帧 Pending、50 次取消，作为失败证据保留。

相机完整 boom 为 5.20m，桥拱实际命中后收短至 0.901m；转向畅通方向后 90 帧单调恢复至 5.1995m。清空相机自己的 HF 数据时，位置和目标点严格冻结，角色运动状态不变，恢复后实际 0.20m 球体终点净空查询通过。跳跃实测高度 0.855m、滞空约 0.567s；起跳、空中、落地阶段均有实际关节变化。30m、70m 两组从空中开始的重力落桥检查通过，后者实际维持 30m/s 终速 60 帧，没有穿透。落地镜头改为瞄准插值角色，并把相机高度滞后限制在 0.65m，原始截图确认全身留在画面内。落地强弱依据上一显示帧的下落速度估算，不宣称测得精确碰撞子步的冲击速度。

CPU 验证包括 11 项碰撞流送与缓存测试、7 项地形/P8 行走集成测试，以及独立的桥路烘焙行为检查，均通过。缓存没有提高原有页数和字节预算；快照仅发布当前需求页，邻页缓存不会扩大碰撞查询授权。完整地图包的 2,472 个文件、444,452,636 字节均与原始路径、大小、SHA-256 清单一致。桥路派生结果保留全部 coverage 和河床高度，以 8cm 净空消除已确认的共面区域。

原生窗口的最终 `native-final/native-experience-validation.json` 为通过：四组配置各 11 项检查，以及 16 项全局检查全部通过，输出八张 2000 × 1125 的引擎原始截图。设置面板阻止行走、跳跃、重置、模式切换和相机输入，关闭面板后无按键残留；正常操作的行走、转向、重置、切换和跳跃落地对照也通过。另在实际系统窗口中用 F1 关闭、重开面板，鼠标关闭 SSAO 并点击导出，确认 JSON 设置与实际渲染状态均为关闭。

本机证据集中于 `E:/3dgs/output/myth-terrain-experience-20261018` 的 `final-experience`、`final-play`、`native-final`、`experience-summary.json`、`actual-ui-validation.json` 和 `source-package-validation.json`。普通引擎帧回读位于终端 UI 合成之前，PNG 不含 egui；`actual-settings-*.png` 则是实际窗口截图，包含设置面板。原生帧率方法和配置结果见 [画面设置与帧率观察](./terrain-showcase-settings)。以上是明确路线与配置的自动验证和有限系统窗口交互，不等于整张地图的人工试玩或商业人物动画验收。

### 历史角色验证记录（77e16fd6，2026-10-18）

本节保留首次 KayKit 骑士接入版本 `77e16fd6` 的结果，早于 Traveler、相机避障、运动表现、桥头净空和设置面板改动，不作为本轮源码的验证结果。当时 Release 构建、仅启用 `terrain` 的示例编译检查，以及以下验证均通过；仅启用 `terrain` 时仍有原先的 `last_timing` 未使用字段警告。

| 验证层 | 实际结果 |
| --- | --- |
| 共享控制器与流式地形集成 | 13 项控制器测试、7 项地形/P8 集成测试通过；包含坡度、跨 Tile、桥面上下、缺页回滚和重定位 |
| 离屏角色路线 | 3,104 个显示帧、23 项检查全部通过；完成西侧引桥到东岸、石栏阻挡、岩石接触滑动、树干阻挡、跳跃落地及真实碰撞缺页后的恢复 |
| 长帧 | 使用真实 `dt=0.1` 输入事务，缺页期间保持控制器、角色与相机状态；首次 Ready 正常前进，无丢弃模拟时间和预算错误 |
| 120Hz 动画 | 连续观察 120 个显示帧，全部保持 Walking_A；其中 60 帧没有物理位移，但已提交速度、动画时间和关节变化保持正常；一秒前进约 2.93 米 |
| 原生窗口 | 使用实际 App 帧时间记录 638 帧，11 项检查全部通过；五张原始截图标签与角色状态一致，Walk/Run 的实际关节姿态变化，Jumped/Landed 均出现，最终 Grounded/Ready，无运行错误或 Stuck |

该历史路线暴露并修复了三个问题：可行走缓坡的法线曾被当作水平墙面反复清除前进速度；完整长帧覆盖范围曾一次性收集过多桥体三角形；高刷新率下曾用单个显示帧位移误判动画速度。该版本保留完整的流送覆盖要求，按每次实际胶囊扫掠范围查询缓存的空间索引，单次查询仍限制 8,192 个三角形；动画依据已提交的控制器速度选择。独立 5.4° 平面用例使用 3 m/s 测试速度，六秒前进从约 3.58 米恢复到 17.60 米，55° 坡面仍被 45° 限制阻挡。

本机原始证据位于 `E:/3dgs/output/myth-terrain-character-20261018`：`final-headless/play-validation.json`、`final-native/native-play-validation.json` 和对应 PNG，失败候选也保留用于追溯。角色沿不规则岩石滑动绕行是允许的接触响应；岩石检查以原始源三角形回放记录姿态，检验示例适配与变换，不是对同一底层碰撞算法的独立证明。以上数据不作为性能基线或整图人工验收结论。

## 准备素材

下列素材准备和程序生成流程适用于从头构建示例或导出新地图；直接打开已有完整地图包时可跳过。

源素材全部来自 [Poly Haven](https://polyhaven.com/)，遵循其 [CC0 许可](https://polyhaven.com/license)。源码仓库保存下载脚本和锁定清单，当前 **73 项**上游文件共 **508,310,398 字节**，另存于缓存；原 43 项保持字节不变，新增成熟杉树 19 项与阔叶树 11 项，天空仍采用 4K HDR。默认缓存 `.local-showcase/terrain-assets` 已被仓库忽略，也可以使用外部磁盘。

```powershell
python scripts/fetch-terrain-showcase-assets.py .local-showcase/terrain-assets
blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python scripts/prepare-terrain-showcase-assets.py -- .local-showcase/terrain-assets
if ($LASTEXITCODE -ne 0) { throw "Base asset preparation failed" }
blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python scripts/prepare-terrain-showcase-forest.py -- .local-showcase/terrain-assets
if ($LASTEXITCODE -ne 0) { throw "Forest preparation failed" }
```

下载器默认读取 `examples/terrain_showcase_support/assets.lock.json`，验证官方长度、MD5 和锁定 SHA256；中断后可重跑。`--refresh-metadata` 是显式更新上游版本的入口，更新后应重新审查素材和锁定清单。旧缓存需要补齐新的 30 项树木源文件，再依次运行两步 Blender 准备：`assets.py` 生成地表、岩石、草蕨及原树基线，`forest.py` 从已认证基线派生四树形。更早的缓存也需要补齐蕨类、独立 Alpha 图、4K HDR 并修正树叶 RGB 编码；只更新示例二进制不会更新旧 GLB。

准备脚本新增按内容哈希命名的图片和 GLB，全部成功后原子更新 `runtime.json`。需要复现历史图时，先完整复制旧缓存，再重建新副本；保留旧缓存及其清单，不删除旧的内容文件。

示例接受源颜色修正的 `preparation_version: 2` 和四树形的 `preparation_version: 3`；更旧清单会在启动时拒绝。两步准备完成后使用 v3，保留 v2 缓存仍可复现单幼杉场景。源文件齐全时无需刷新上游元数据。

Blender 以后台模式只附加明确指定的作者对象，不开启或执行源文件脚本。四树形使用幼杉 A、成熟杉树 B/C、阔叶树，统一以实际活干底部截面定义枢轴，按材质拆分后在部件预算内简化木质网格；杉树针叶卡保留完整作者选定 LOD 几何。每棵树选择一个完整 `variant`，同家族部件在 P6 中共享相同位置、旋转和尺度。材质采用源颜色、法线、粗糙度和覆盖的明确 glTF PBR 子集。

`runtime.json` 记录实际 Blender 版本、家族、源模型与运行几何三角数、来源纹理和每个 GLB 的 SHA256。准备脚本在导入前重新核对锁定清单中每个源文件的实际长度与 SHA256，全部处理成功才原子替换运行清单；失败时保留旧清单。当前候选整树三角数分别为：幼杉 **14,654**、成熟 B 杉 **44,649**、成熟 C 杉 **18,838**、阔叶树 **69,718**；岩石 3,000、草丛 2,500、蕨类 784，未变化的三类 runtime 字节继续校验复用。实际引擎同机位对照见混合林记录，三角数不是视觉质量验收。

阔叶叶片使用约 60k 三角的 collapse 候选，多视角 CPU alpha 对照中最差源覆盖保留率为 **86.42%**。该候选存在覆盖损失，不能表述为无损或“96% 检查通过”；保边界的另一减面方法已被拒绝。杉树针叶几何完整保留与阔叶叶片减面是两种不同处理，具体限制及实际引擎对照见 [混合林与角色移动节奏](./terrain-showcase-forest)。

草与蕨类的官方 glTF 引用 RGB 漫反射图，透明度来自另一张独立 Alpha 图。树叶还存在 16-bit sRGB PNG 经 Blender 多图通道合并后被额外线性化的问题。当前脚本先把经过认证的源编码 RGB 与线性 Alpha 按原 UV 预打包成单张 16-bit RGBA PNG，让 glTF 直接复制图片原字节；着色时颜色按 sRGB 解码一次，Alpha、Normal 和 ARM/roughness 按线性用途读取，避免用 tint 或曝光抵消转换错误。`runtime.json` 同时记录预打包图片的源路径、编码、位深和哈希。

发布前检查 GLB 内确实包含 RGBA PNG，避免只设置 MASK 却仍然绘制整张叶片卡。植被透明材质统一为 MASK 0.28，保留源 alpha 图、双面设置、深度写入与阴影；保留 alpha 纹理不代表减面后的阔叶几何覆盖无损。作者 Blender 程序 tint 与 Translucent/Transparent 组合没有烘焙到当前 glTF PBR，树叶仍缺少真实薄叶透射。当前使用离线选定的作者 LOD 与部件预算，并非按相机距离切换的多档植被 LOD 系统。

## 程序生成、运行与截图

```powershell
cargo run --release --example terrain_showcase --features terrain -- --assets .local-showcase/terrain-assets
```

交互操作：右键拖动视角，`W/A/S/D` 飞行，`Q/E` 降低/抬高，`Shift` 加速，`1/2/3` 返回固定构图。自由飞行用于检查场景与流送，不接管游戏角色碰撞。

```powershell
# 离屏：1600 × 900，三个固定镜头，完成后退出。
cargo run --release --example terrain_showcase --features terrain,rdg_bench_support -- --headless --assets .local-showcase/terrain-assets --output .local-showcase/terrain-captures

# 原生窗口：执行相同固定镜头，再自动退出。
cargo run --release --example terrain_showcase --features terrain,rdg_bench_support -- --capture --assets .local-showcase/terrain-assets --output .local-showcase/terrain-native
```

输出包括可编辑源快照、发布后的 `.myth-terrain` 及 sidecar、三个 PNG、`showcase.json` 中逐镜头的真实驻留、眼点、目标点、垂直视场和可选 GPU 时间。`--camera 1` 或 `2` 可以从后续镜头开始迭代。`--no-ssao` 可在独立输出目录检查接触遮蔽开关，报告会记录实际状态；它是诊断选项，最终截图默认开启 SSAO。启动时会重新生成确定性地图，不修改此前 P0–P8 验收目录。

主镜头使用岸上约 2 米的视高与 44° 视场，近处的草甸、蕨叶、苔石和杉树框出中景石桥。另两个镜头分别检查沿河细节和山谷全貌。低草采用抖动分布形成连续基底，其上穿插较高草和蕨类，避免把地面分割成清晰的椭圆草团。树与岸石由低频生态分布场形成疏密变化；较大扫描岩体位于坡脚并埋入地表，前景岩石保留足够的体量，仍是 P6 内容实例。

旧单幼杉地图编排 386 棵树（1,158 个同步材质部件）、217 个岩石、5,000 丛草和 537 丛蕨类。新版独立源内容回放确认原 386 个树木锚点完全相同，其中幼杉 67、成熟 B 杉 116、成熟 C 杉 117、阔叶树 86，共 1,391 个同族同步变换的材质部件。树木株数保持，不能把分件增加称作更多棵树。这些是源内容数量，某个镜头实际提交的数量仍取决于各类独立的加载距离、相机位置和驻留状态。

## 导出原生地图

地图可保存为编辑器直接打开的 `CedarCrossing.mythscene`，无需创建 Myth Project。它包含地形绑定、植被原型、桥梁与岸边饰面、材质、灯光、环境和三个已编排相机。先按上文准备素材，再从仓库根目录导出：

```powershell
cargo run --release --example terrain_showcase --features terrain,scene-io -- --headless --assets .local-showcase/terrain-assets --export-map .local-showcase/maps/CedarCrossing
```

导出器等待资源和三条地形流送路径就绪后保存文件并退出。目标目录内不能已有 `CedarCrossing.mythscene`；再次导出请换一个新目录，保留此前地图的手工编辑。

本轮已导出的地图包位于 `D:/myth/output/maps/CedarCrossingMixedForestV2`，原 `CedarCrossing` 与混合林首版均保留。使用当前源码构建的编辑器打开新版：

```powershell
cargo run --release -p myth_editor -- "D:/myth/output/maps/CedarCrossingMixedForestV2/CedarCrossing.mythscene"
```

也可启动编辑器，选择 **File → Open**，打开同一个 `.mythscene` 文件。首次加载会通过已有的 showcase 元数据选择 **Active scene camera**；在视口相机菜单中可切换主镜头、沿河镜头和山谷俯瞰镜头。地形和植被异步加载，打开后等待流送完成。编辑器已配置通用桌面地形预览预算，以支持原始四层 2K 地表与独立植被内容；旧版编辑器需要重新构建。

请整体复制或移动 `CedarCrossingMixedForestV2` 文件夹。主文件使用相对引用，依赖包括 `CedarCrossing.mythscene.assets/` 内的原生几何与图片、`assets/` 内复制的植被原型，以及 `terrain/` 内发布的高度场、P6/P8 清单、数据页、源高度场和编辑恢复快照。只复制 `.mythscene` 会丢失资源；完整地图包打开时不再依赖原始素材缓存。源高度场及 `.myth-terrain-edit.json` 保留后续地形编辑和重建所需数据。

原生场景保留标准 HDR 环境、阴影、SSAO、SSR、Bloom、色调映射和相机 AA。示例专用的空气透视 RDG pass 属于示例宿主代码，没有序列化进地图；`terrain_showcase --map` 会由宿主继续添加该效果，编辑器预览不会，因此编辑器远山雾感可能不同。原生地图不承诺与带该 pass 的示例逐像素一致。

可使用真实编辑器加载路径做离屏验证，遍历地图内全部相机，等待 HF、P6、P8 稳定后输出 PNG 和驻留报告：

```powershell
cargo run --release -p myth_editor --example terrain_map -- --scene "D:/myth/output/maps/CedarCrossingMixedForestV2/CedarCrossing.mythscene" --output .local-showcase/map-validation --require-streaming
```

`--require-streaming` 要求实际出现树木、岩石、草蕨和线性内容，并观察到内容页加载与卸载。输出的 `terrain-map-validation.json` 记录每个相机的渲染结果、文件哈希和流送状态；该程序不修改地图。

## 场景组成与边界

| 元素 | 实现 |
| --- | --- |
| 512 米地表与山脊 | 1 米采样间距，256 个 32 × 32 基础 Tile，最大 LOD 4 的 Cook 数据 |
| 地表 | Leafy Grass / Aerial Rocks / Rocky Gravel / Brown Mud 四层 PBR；坡度、湿度、林下腐殖质和宏观噪声共同控制权重 |
| 杉树、苔石、草丛、蕨类 | P6 独立内容 manifest/page，稳定 authored 身份；各类加载距离独立 |
| 河床与道路 | P8 对源地形高度和权重的可重复烘焙 |
| 不规则泥岸 | P8 的 Road 整形剖面复用于两条岸线：4 米泥质岸坡、3 米过渡肩，在 1 米采样下改变真实高度数据；岸线高度与宽度均有变化 |
| 水面、桥面 | P8 单独几何流送；周期细波纹法线、IOR 1.333 的深水色表面，HF SSR 与 HDR 反射回退；桥面碰撞由线性内容提供 |
| 局部浅滩饰面 | 窄而断续的透明泡沫带，按实际 P8 折线与水面高度放置，保持河道大部分区域清晰 |
| 石桥立面和栏杆 | 47 块带倒角的楔石、凸出楔心、连续拱腹、错缝砌石、双层栏墙与压顶；完整翼墙基础下埋并沿引桥路肩降入地面，合并为四个 Scene 材质批次 |
| 光照与天空 | HDR IBL、方向光阴影、SSAO、TAA/FXAA、深度感知空气透视、轻量 Bloom 与 AgX 色调映射 |

Physical 材质按完整渲染视口归一化片元像素位置，再采样半分辨率 SSAO。未带 authored tangent 的几何用未归一化眼向量构造派生切线坐标架，并与 glTF 的副切线方向一致；普通和 clearcoat 法线遵循同一约定。这两处着色修复有独立 GPU fixture，不能用材质参数调整替代。

1 米是源高度场的采样间距。运行时近处细化、远处按 2 像素误差目标选择 LOD；HF 相机焦点使用 180 米加载半径与 230 米卸载半径，P6 植被和 P8 线性内容使用各自独立的驻留半径。整张地图无需同时以最细采样驻留。

地表的重复周期按素材真实尺度设置：林地 2.5 米、岩壁 48 米、碎石 2 米、湿土 2 米。岩壁原素材记录的覆盖范围约为 50 米，48 米周期用于当前山坡构图；把它压成几米的小贴片会产生失真的密集重复。宏观权重噪声形成较大的土壤和岩石斑块，96 × 112 米的轻微宏观调制补充变化。法线细节从 80 米开始渐弱，到 320 米结束，远景轮廓仍来自真实地形。

原生地图中的普通桥梁显示网格不会自动成为碰撞体；本示例的角色宿主显式注册四个桥梁批次的三角形，用于石栏和桥体阻挡。P8 独立提供高 13.4 米、长 38 米、宽 5.2 米的桥面。场景没有船只、水流物理、交互砍树、动态天气或体积雾。水面是不透明的深水近似，借助真实屏幕空间反射呈现桥与岸边，屏幕外由 HDR 环境反射补足；局部泡沫是静态透明饰面，没有水体透射、折射、体积吸收或流体模拟。空气透视是示例自有的 HDR 后处理 pass，使用当前采样深度和透视相机的实际近裁面重建视距，程序生成的三个镜头使用 0.1 米近裁面；正交相机跳过此效果。它没有体积散射或光束。新作者侧提供四种树形，旧地图仍保留其单幼杉资源；大规模项目还需要更丰富的品种、经过人工检查的 LOD 与按平台制定的植被阴影预算。

## 首轮打磨验证（历史）

本节保留 `1c45f364` 首轮打磨的运行数据，供比较开销与驻留，不是后续源码的验证结果。当前真实感修正、被拒绝候选和最终运行记录见 [真实感修正记录](./terrain-showcase-realism)。首轮关于树冠已有 RGBA 的检查未覆盖 RGB 编码正确性，后续已定位并修复额外压暗；首轮实图也存在草地分布和构图的局部退步。

2026-10-18 的最终 Release 离屏运行 `candidate-04-lod` 和原生窗口运行 `final-native` 均完成三个固定镜头，写出 PNG/JSON 并以退出码 0 结束。逐镜头核对 `showcase.json`：HF、P6、P8 均达到 settled，三条路径的 `last_error` 均为空；每个镜头 P8 驻留 7 个 Region，实际激活并绘制 471 个线性网格。第三镜头时累计卸载岩石 3 页、草丛 85 页、蕨类 95 页，树木卸载为 0 页。

离屏回读尺寸为 1600 × 900，原生窗口受本机 1.25 倍 DPI 缩放影响，实际回读为 2000 × 1125。两种模式使用同一 2 像素误差目标，像素数较多的原生窗口会进一步细化 HF，不能把时间差仅归因于窗口模式。P6 的 `grass_instances` 同时包含草丛和归入 Grass 类的蕨类。

| 镜头 | HF 活动页：离屏 / 原生 | P6 提交部件 / 草蕨 | 离屏 GPU 中位数（ms）/ 样本数 | 原生 GPU 中位数（ms）/ 样本数 |
| --- | ---: | ---: | ---: | ---: |
| Cedar Crossing | 190 / 220 | 5,612 / 4,303 | 20.249 / 62 | 26.341 / 32 |
| River Walk | 220 / 241 | 5,939 / 4,609 | 19.985 / 61 | 25.669 / 31 |
| Valley Overlook | 220 / 235 | 1,462 / 181 | 14.914 / 40 | 20.299 / 31 |

本轮使用相同三个机位比较打磨前后画面，完整实图、GPU 时间范围和证据位置集中记录在 [画面打磨记录](./terrain-showcase-polish)。`showcase-art6` 和 `showcase-native-final` 是此前 P9 交付的历史基线，不作为本轮改动的运行结果。

截图流程中的 GPU 时间包含场景的 SSR、阴影和后处理，不是稳定性能基线、完整帧时间或跨设备帧率承诺。原生自动捕获验证窗口渲染与正常退出，不替代长期自由漫游和人工交互验收；大世界性能使用独立 P9 矩阵。本轮实图对比用于评估植被层次、真实材质尺度、岸线连续性和砌石结构的改进，不代表商业 3A 美术验收通过。

## 素材署名

来源页、作者、许可证和逐文件哈希也保存在下载锁定清单中。虽然 CC0 不要求署名，此处保留作者信息与来源，便于审计、替换和继续制作。

| 素材 | 作者 | 用途 |
| --- | --- | --- |
| [Aerial Rocks 02](https://polyhaven.com/a/aerial_rocks_02) | Rob Tuytel | 岩壁地表 |
| [Castle Wall Variation](https://polyhaven.com/a/castle_wall_varriation) | Rob Tuytel | 石桥砌石 |
| [Leafy Grass](https://polyhaven.com/a/leafy_grass) | Charlotte Baglioni | 草地与林下覆盖 |
| [Rocky Gravel](https://polyhaven.com/a/rocky_gravel) | Dario Barresi、Dimitrios Savva | 道路、河岸 |
| [Brown Mud Leaves 01](https://polyhaven.com/a/brown_mud_leaves_01) | Rob Tuytel | 湿土 |
| [Fir Sapling Medium](https://polyhaven.com/a/fir_sapling_medium) | Rob Tuytel、Rico Cilliers | 杉树 |
| [Fir Tree 01](https://polyhaven.com/a/fir_tree_01) | Rob Tuytel、Rico Cilliers | 成熟杉树 B/C 家族 |
| [Tree Small 02](https://polyhaven.com/a/tree_small_02) | Rico Cilliers | 宽冠阔叶家族 |
| [Rock Moss Set 01](https://polyhaven.com/a/rock_moss_set_01) | Kless Gyzen | 苔石 |
| [Grass Medium 01](https://polyhaven.com/a/grass_medium_01) | Rob Tuytel、Rico Cilliers | 草丛 |
| [Fern 02](https://polyhaven.com/a/fern_02) | Rob Tuytel、Rico Cilliers | 林下与岸边蕨类 |
| [Kloofendal 48d Partly Cloudy Pure Sky](https://polyhaven.com/a/kloofendal_48d_partly_cloudy_puresky) | Greg Zaal、Jarod Guest | HDR 光照与天空 |
| [Mudeater Animated](https://opengameart.org/content/mudeater-animated) | CDmir、TinyWorlds | 默认旅行者模型、站立与行走；CC0 |
| [Universal Animation Library Standard](https://opengameart.org/content/universal-animation-library) | Quaternius；动作贡献 Gonzalo Furnier | 跑步、起跳、空中与落地动作 |
| [KayKit Adventurers](https://kaylousberg.itch.io/kaykit-adventurers) | Kay Lousberg | 旧骑士回退素材 |
