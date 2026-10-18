# Cedar Crossing 地形展示场景

`terrain_showcase` 是一张 512 × 512 米的杉林河谷：四层实拍地表、山脊、蜿蜒河床、林间道路、分块砌石拱桥，以及独立流送的树木、苔石、草丛和蕨类。它使用真实 Heightfield、P6 内容流送和 P8 线性内容，支持在场景中自由飞行、观察加载与卸载。

场景以写实地图展示为目标。第三方照片与几何经过离线处理，镜头构图、材质、曝光与轮廓以引擎的实际输出检查；“3A”是美术方向，不是未经人工验收的质量等级。当前源颜色、接触遮蔽、法线坐标架和地被衔接的同机位证据见 [真实感修正记录](./terrain-showcase-realism)；[首轮打磨记录](./terrain-showcase-polish) 保留此前结果与历史数据。大世界规模、驻留预算和性能结论见 [P9 验证记录](../architecture/terrain-p9-validation)。

![Cedar Crossing 实际引擎截图](/images/terrain-cedar-crossing.png)

预览为 Myth 的 Release 构建在 1600 × 900 分辨率下直接输出的原始画面。地表纹理、杉树、苔石、草丛、蕨类和 HDR 天空来自下列 CC0 素材；地形高度、河道、道路、桥梁几何、内容分布及光照由本示例生成。完整源素材由锁定清单下载到独立缓存。

## 打开已有原生地图

已有完整地图包时，`terrain_showcase` 可以直接读取 `.mythscene`，也可用于预览编辑器保存后的地图：

```powershell
cargo run --release --example terrain_showcase --features terrain,scene-io -- --map "D:/myth/output/maps/CedarCrossing/CedarCrossing.mythscene"
```

此模式从地图及其相对引用加载资源，不需要 `--assets`、原始素材缓存或重新准备 Blender 素材，不调用示例的程序生成和地形构建，也不改写输入地图及资源。移动或分享时需要保留完整 `CedarCrossing` 目录，不能只复制 `.mythscene`。默认保留文件中的相机、材质、灯光、环境和标准效果设置；`--no-ssao` 可显式关闭本次预览的 SSAO。

右键拖动视角，`W/A/S/D` 飞行，`Q/E` 降低/抬高，`Shift` 加速。机位按文件中的活动相机在前、其余相机按文档节点顺序排列；`1/2/3` 切换前三个机位，`--camera N` 以从零开始的同一顺序选择起始机位。当前 Cedar Crossing 地图包的顺序为主镜头、沿河镜头、山谷俯瞰镜头；编辑文件的活动相机和节点顺序后，示例会使用编辑后的顺序。

```powershell
# 离屏：1600 × 900，从选定的起始机位依次捕获地图内机位，完成后退出。
cargo run --release --example terrain_showcase --features terrain,scene-io -- --map "D:/myth/output/maps/CedarCrossing/CedarCrossing.mythscene" --headless --output .local-showcase/map-showcase-captures

# 原生窗口：依次捕获地图内机位，完成后退出。
cargo run --release --example terrain_showcase --features terrain,scene-io -- --map "D:/myth/output/maps/CedarCrossing/CedarCrossing.mythscene" --capture --output .local-showcase/map-showcase-native
```

捕获结果为指定输出目录中的 PNG 和 `showcase.json`，记录实际相机和地形流送状态；可附加 `rdg_bench_support` feature 记录 GPU 时间。使用独立输出目录保存不同预览结果。此模式不会重新写出源快照或地形 Cook 数据。`--map` 和 `--export-map` 互斥：前者读取已有地图，后者按下文从程序生成场景导出新地图。

示例宿主仍为透视相机添加自身的空气透视，并使用当前相机的实际近裁面重建距离；正交相机跳过该效果。这一 pass 不属于地图内保存的标准效果，编辑器打开同一文件时远山雾感仍可能不同。

2026-10-18 的 Release `--map` 验证完成离屏与跨盘副本的原生窗口三机位捕获，并以退出码 0 结束；回读尺寸分别为 1600 × 900 和 2000 × 1125。各机位 HF、P6、P8 均达到 settled 且无错误，P6 最终累计加载 798 页、卸载 183 页；P8 加载 7 页，本路线未触发其卸载。传入不存在的 `--assets` 路径仍成功，输出仅有 PNG 和 JSON，没有重建地形；原交付包 2,472 个文件的路径、长度与 SHA256 均保持不变。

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
cargo run --release --example terrain_showcase --features terrain,scene-io -- --map "D:/myth/output/maps/CedarCrossing/CedarCrossing.mythscene" --play
```

单独使用 `--map` 仍从飞行预览开始，`Tab` 可进入或退出角色模式。角色从西侧引桥出生，使用 `W/A/S/D` 行走、`Shift` 跑步、`Space` 跳跃、右键拖动视角；`R` 重新在初始西侧引桥寻找安全落脚点。窗口标题显示 `Grounded`、`Airborne` 或碰撞加载状态。碰撞数据尚未就绪时，角色、速度和视角保持原状，跳跃请求保留到可执行的帧；查询失败时安全暂停并显示错误，可等待重试或按 `R` 重置。

角色使用仓库内的 `examples/assets/characters/kaykit-knight/Knight-locomotion.glb`，来自 [Kay Lousberg 的 KayKit Adventurers](https://kaylousberg.itch.io/kaykit-adventurers) 和 [作者官方仓库](https://github.com/KayKit-Game-Assets/KayKit-Character-Pack-Adventures-1.0)，按 CC0 许可分发。对应目录保留原始许可证、固定来源与哈希清单。它是用于检验行走、碰撞和骨骼动画的造型化骑士，尚未与写实场景统一美术风格。模型已随示例提供；需要复现时，从仓库根目录执行 `python scripts/prepare-terrain-showcase-character.py`，脚本验证固定上游文件并只保留 Idle、Walking_A、Running_A 等所需资源，不需要 Blender。

可用 `--character PATH` 指定其他 GLB，但必须包含 `Idle`、`Walking_A`、`Running_A` 三个动画，并兼容当前 Y 轴向上、+Z 朝前、脚底位于原点且没有水平根运动的约定。当前角色缩放按 Knight 的约 1.8 米身高设定，不会自动重定向动画或适配不同体型。角色和交互由示例宿主管理，打开、行走和自动验证不会把角色写入原生地图包。

碰撞单独加载 LOD0 地形，不受画面远近 LOD 或可见页卸载控制；桥面使用独立 P8 数据。当前 Cedar Crossing 的四个桥梁显示批次显式注册其实际三角形，因此石栏和桥体也参与阻挡；P6 岩石使用运行原型的实际三角形，树木仅以 `tree-0` 对应的简化树干盒参与碰撞。草丛、树叶和水面不阻挡角色，水体尚无游泳或浮力；角色可落到河床地形。缺少所需地形、P8 或障碍物数据时暂停整个移动事务，不把未知区域当成空气。第三人称跟随相机目前没有避障，靠近山壁、桥体或植被时可能穿入几何。

### 角色自动验证

```powershell
# 离屏：复用角色输入和更新路径，记录碰撞行为与原始截图。
cargo run --release --example terrain_showcase --features terrain,scene-io -- --map "D:/myth/output/maps/CedarCrossing/CedarCrossing.mythscene" --play-capture --headless --output .local-showcase/player-captures

# 原生窗口：有限的行走、跑步、跳跃和落地捕获，完成后自动退出。
cargo run --release --example terrain_showcase --features terrain,scene-io -- --map "D:/myth/output/maps/CedarCrossing/CedarCrossing.mythscene" --play-native-capture --output .local-showcase/player-native
```

两种模式都通过引擎 Input 接口注入按键，经过实际角色控制、碰撞查询和渲染流程；它们不发送系统键鼠，也不等于人工操作验收。离屏结果保存在 `play-validation.json` 和 `play-*.png`，原生窗口结果保存在 `native-play-validation.json` 和 `native-player-*.png`。报告记录位置、接触、加载暂停、跳跃落地、动画播放状态及实际关节姿态变化；原生模式使用窗口的真实帧时间，不能把显示帧数当成固定模拟时长。普通 `--capture` 仍用于地图内相机，角色应使用这里的专用选项。运行报告中的检查结果用于对应路线的验收，不代表整张地图或所有碰撞行为已经通过验证。

### 本轮角色验证记录（2026-10-18）

Release 构建、仅启用 `terrain` 的示例编译检查，以及以下验证均通过。仅启用 `terrain` 时仍有原先的 `last_timing` 未使用字段警告。

| 验证层 | 实际结果 |
| --- | --- |
| 共享控制器与流式地形集成 | 13 项控制器测试、7 项地形/P8 集成测试通过；包含坡度、跨 Tile、桥面上下、缺页回滚和重定位 |
| 离屏角色路线 | 3,104 个显示帧、23 项检查全部通过；完成西侧引桥到东岸、石栏阻挡、岩石接触滑动、树干阻挡、跳跃落地及真实碰撞缺页后的恢复 |
| 长帧 | 使用真实 `dt=0.1` 输入事务，缺页期间保持控制器、角色与相机状态；首次 Ready 正常前进，无丢弃模拟时间和预算错误 |
| 120Hz 动画 | 连续观察 120 个显示帧，全部保持 Walking_A；其中 60 帧没有物理位移，但已提交速度、动画时间和关节变化保持正常；一秒前进约 2.93 米 |
| 原生窗口 | 使用实际 App 帧时间记录 638 帧，11 项检查全部通过；五张原始截图标签与角色状态一致，Walk/Run 的实际关节姿态变化，Jumped/Landed 均出现，最终 Grounded/Ready，无运行错误或 Stuck |

这次路线验证暴露并修复了三个问题：可行走缓坡的法线曾被当作水平墙面反复清除前进速度；完整长帧覆盖范围曾一次性收集过多桥体三角形；高刷新率下曾用单个显示帧位移误判动画速度。现在保留完整的流送覆盖要求，按每次实际胶囊扫掠范围查询缓存的空间索引，单次查询仍限制 8,192 个三角形；动画依据已提交的控制器速度选择。独立 5.4° 平面用例中，六秒前进从约 3.58 米恢复到 17.60 米，55° 坡面仍被 45° 限制阻挡。

本机原始证据位于 `E:/3dgs/output/myth-terrain-character-20261018`：`final-headless/play-validation.json`、`final-native/native-play-validation.json` 和对应 PNG，失败候选也保留用于追溯。角色沿不规则岩石滑动绕行是允许的接触响应；岩石检查以原始源三角形回放记录姿态，检验示例适配与变换，不是对同一底层碰撞算法的独立证明。以上数据不作为性能基线或整图人工验收结论。

## 准备素材

下列素材准备和程序生成流程适用于从头构建示例或导出新地图；直接打开已有完整地图包时可跳过。

源素材全部来自 [Poly Haven](https://polyhaven.com/)，遵循其 [CC0 许可](https://polyhaven.com/license)。源码仓库保存下载脚本和锁定清单，43 项上游文件共 149,361,623 字节，约 142.44 MiB，另存于缓存；天空采用 4K HDR。默认缓存 `.local-showcase/terrain-assets` 已被仓库忽略，也可以使用外部磁盘。

```powershell
python scripts/fetch-terrain-showcase-assets.py .local-showcase/terrain-assets
blender --background --factory-startup --disable-autoexec --python scripts/prepare-terrain-showcase-assets.py -- .local-showcase/terrain-assets
```

下载器默认读取 `examples/terrain_showcase_support/assets.lock.json`，验证官方长度、MD5 和锁定 SHA256；中断后可重跑。`--refresh-metadata` 是显式更新上游版本的入口，更新后应重新审查素材和锁定清单。较旧缓存需要重新执行下载和准备命令，补齐蕨类、独立 Alpha 图和 4K HDR。已拥有全部 43 项源文件的首轮缓存也要使用当前准备脚本重建，才能修正树叶 RGB 编码；只更新示例二进制不会更新旧 GLB。

准备脚本新增按内容哈希命名的图片和 GLB，全部成功后原子更新 `runtime.json`。需要复现历史图时，先完整复制旧缓存，再重建新副本；保留旧缓存及其清单，不删除旧的内容文件。

当前示例要求运行清单包含 `preparation_version: 2`。旧清单会在启动时被拒绝并提示重新准备，避免源码已更新却继续加载压暗的树叶 GLB。源文件齐全时，执行上面的 Blender 准备命令即可生成新清单；无需刷新上游元数据。

Blender 以后台模式选取一个模型变体、将基部放回原点、树木选用作者 LOD1 并完整保留所有几何，岩石、草丛与蕨类先按材质拆分再按部件预算简化，生成六个独立 GLB，其中树木占三个材质部件。每个树木部件在 P6 中共享相同位置、旋转和尺度；材质采用源颜色、法线、粗糙度和覆盖的明确 glTF PBR 子集。

`runtime.json` 记录实际 Blender 版本、源模型三角数、运行几何三角数和每个 GLB 的 SHA256。准备脚本在导入前重新核对锁定清单中每个源文件的实际长度与 SHA256，全部处理成功才原子替换运行清单；校验或导出失败时保留旧运行清单。当前运行几何为一棵树 19,016 三角（完整枝干 10,300、作者叶簇贴片 8,716）、岩石 3,000 三角、草丛 2,500 三角、蕨类 784 三角；蕨类低于 3,500 三角的简化上限，保留源几何。树木直接采用官方 `.blend` 中的 `fir_sapling_medium_a_LOD1`，不再对针叶做整体自动减面；脚本只附加这个指定的数据对象，不开启或执行源文件脚本。

草与蕨类的官方 glTF 引用 RGB 漫反射图，透明度来自另一张独立 Alpha 图。树叶还存在 16-bit sRGB PNG 经 Blender 多图通道合并后被额外线性化的问题。当前脚本先把经过认证的源编码 RGB 与线性 Alpha 按原 UV 预打包成单张 16-bit RGBA PNG，让 glTF 直接复制图片原字节；着色时颜色按 sRGB 解码一次，Alpha、Normal 和 ARM/roughness 按线性用途读取，避免用 tint 或曝光抵消转换错误。`runtime.json` 同时记录预打包图片的源路径、编码、位深和哈希。

发布前检查 GLB 内确实包含 RGBA PNG，避免只设置 MASK 却仍然绘制整张叶片卡。所有植被的透明材质统一为 MASK 0.28，保持源覆盖、双面设置、深度写入与阴影。作者 Blender 程序 tint 与 Translucent/Transparent 组合没有烘焙到当前 glTF PBR；树叶仍缺少真实薄叶透射。当前使用固定作者 LOD，并非按相机距离切换的多档植被 LOD 系统。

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

整张地图编排 386 棵树（1,158 个同步材质部件）、217 个岩石、5,000 丛草和 537 丛蕨类。这些是源内容数量；某个镜头实际提交的数量还取决于各类独立的加载距离、相机位置和驻留状态。

## 导出原生地图

地图可保存为编辑器直接打开的 `CedarCrossing.mythscene`，无需创建 Myth Project。它包含地形绑定、植被原型、桥梁与岸边饰面、材质、灯光、环境和三个已编排相机。先按上文准备素材，再从仓库根目录导出：

```powershell
cargo run --release --example terrain_showcase --features terrain,scene-io -- --headless --assets .local-showcase/terrain-assets --export-map .local-showcase/maps/CedarCrossing
```

导出器等待资源和三条地形流送路径就绪后保存文件并退出。目标目录内不能已有 `CedarCrossing.mythscene`；再次导出请换一个新目录，保留此前地图的手工编辑。

本次工作区的地图包位于 `D:/myth/output/maps/CedarCrossing`。使用当前源码构建的编辑器打开：

```powershell
cargo run --release -p myth_editor -- "D:/myth/output/maps/CedarCrossing/CedarCrossing.mythscene"
```

也可启动编辑器，选择 **File → Open**，打开同一个 `.mythscene` 文件。首次加载会通过已有的 showcase 元数据选择 **Active scene camera**；在视口相机菜单中可切换主镜头、沿河镜头和山谷俯瞰镜头。地形和植被异步加载，打开后等待流送完成。编辑器已配置通用桌面地形预览预算，以支持原始四层 2K 地表与独立植被内容；旧版编辑器需要重新构建。

请整体复制或移动 `CedarCrossing` 文件夹。主文件使用相对引用，依赖包括 `CedarCrossing.mythscene.assets/` 内的原生几何与图片、`assets/` 内复制的植被原型，以及 `terrain/` 内发布的高度场、P6/P8 清单、数据页、源高度场和编辑恢复快照。只复制 `.mythscene` 会丢失资源；完整地图包打开时不再依赖原始素材缓存。源高度场及 `.myth-terrain-edit.json` 保留后续地形编辑和重建所需数据。

原生场景保留标准 HDR 环境、阴影、SSAO、SSR、Bloom、色调映射和相机 AA。示例专用的空气透视 RDG pass 属于示例宿主代码，没有序列化进地图；`terrain_showcase --map` 会由宿主继续添加该效果，编辑器预览不会，因此编辑器远山雾感可能不同。原生地图不承诺与带该 pass 的示例逐像素一致。

可使用真实编辑器加载路径做离屏验证，遍历地图内全部相机，等待 HF、P6、P8 稳定后输出 PNG 和驻留报告：

```powershell
cargo run --release -p myth_editor --example terrain_map -- --scene "D:/myth/output/maps/CedarCrossing/CedarCrossing.mythscene" --output .local-showcase/map-validation --require-streaming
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

原生地图中的普通桥梁显示网格不会自动成为碰撞体；本示例的角色宿主显式注册四个桥梁批次的三角形，用于石栏和桥体阻挡。P8 独立提供高 13.4 米、长 38 米、宽 5.2 米的桥面。场景没有船只、水流物理、交互砍树、动态天气或体积雾。水面是不透明的深水近似，借助真实屏幕空间反射呈现桥与岸边，屏幕外由 HDR 环境反射补足；局部泡沫是静态透明饰面，没有水体透射、折射、体积吸收或流体模拟。空气透视是示例自有的 HDR 后处理 pass，使用当前采样深度和透视相机的实际近裁面重建视距，程序生成的三个镜头使用 0.1 米近裁面；正交相机跳过此效果。它没有体积散射或光束。树木仍采用同一模型的尺度和朝向变体；大规模项目需要更多品种、经过人工检查的 LOD 与按平台制定的植被阴影预算。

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
| [Rock Moss Set 01](https://polyhaven.com/a/rock_moss_set_01) | Kless Gyzen | 苔石 |
| [Grass Medium 01](https://polyhaven.com/a/grass_medium_01) | Rob Tuytel、Rico Cilliers | 草丛 |
| [Fern 02](https://polyhaven.com/a/fern_02) | Rob Tuytel、Rico Cilliers | 林下与岸边蕨类 |
| [Kloofendal 48d Partly Cloudy Pure Sky](https://polyhaven.com/a/kloofendal_48d_partly_cloudy_puresky) | Greg Zaal、Jarod Guest | HDR 光照与天空 |
