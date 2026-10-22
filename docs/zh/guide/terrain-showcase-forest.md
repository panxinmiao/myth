# 混合林与角色移动节奏

本轮针对两处体验调整 `terrain_showcase`：用四种完整树形替换原先反复缩放的一种幼杉，并提高角色行走、跑步的位移与地面动画节奏。新森林沿用既有种植位置，不靠增加树木株数制造丰富度；道路、桥头与相机周围的空隙继续保留。

独立混合林地图已导出到 `D:/myth/output/maps/CedarCrossingMixedForestV2/CedarCrossing.mythscene`，并通过直接重新打开文件后的三个地图相机检查。新速度、Shift 切换与连续起落路线 **64 项检查通过**，移动碰撞 **39 项通过**，桥头、高落差与相机体验 **58 项通过**，新影片与范围见下文。自动输入、画面证据与系统操作分别记录，不用此前 Erika 的结果代替本轮检查。

以下为相同主机位的实际引擎原始图片，先旧单幼杉，再新版混合林；最后一张为新版俯瞰。它们证明对应地图的实际渲染外观，不代替动态碰撞、操作或 FPS 验证。

![旧地图：同一幼杉反复缩放](/images/terrain-forest-before.png)

![新版地图：成熟杉树、阔叶树与幼杉形成不同冠层](/images/terrain-forest-after.png)

![新版混合林的山谷俯瞰](/images/terrain-forest-overlook.png)

## 四种树形

新增素材来自 Poly Haven 的 [Fir Tree 01](https://polyhaven.com/a/fir_tree_01) 与 [Tree Small 02](https://polyhaven.com/a/tree_small_02)，沿用已有 [Fir Sapling Medium](https://polyhaven.com/a/fir_sapling_medium)。官方按 [CC0](https://polyhaven.com/license) 发布；源文件、作者、上游校验值及本地 SHA-256 记录在锁定清单中。成熟杉树保留作者的 B、C 两个不同树形，阔叶树补充低而宽的树冠。

| 作者侧家族 | 来源对象 | 原始高度约值 | 作者侧实例缩放 |
| --- | --- | ---: | --- |
| `fir-sapling-a` | `fir_sapling_medium_a_LOD1` | 8.86m | 0.85–1.20，少量更新幼树 |
| `fir-mature-b` | `fir_tree_01_b_LOD1` | 14.08m | 0.85–1.20，较密的成熟树冠 |
| `fir-mature-c` | `fir_tree_01_c_LOD1` | 14.55m | 0.85–1.20，另一成熟轮廓 |
| `broadleaf-small-a` | `tree_small_02_LOD1` | 4.56m | 1.65–2.25，形成约 7.5–10.3m 的宽冠层 |

表中缩放是作者侧允许范围，实际分布受树龄值与近桥上限约束，不代表每个端点都恰好有实例。阔叶源树近地干截面约 15cm，放大后约为 25–34cm；成熟 C 杉树相应截面约 24cm，相比旧幼杉约 7cm 的细干形成明显体量差异。这些值来自指定高度的源截面，不是整根树干的统一直径，也不等同于底部根盘宽度。

确定性分布以成熟杉树为主体，河谷台地有较高阔叶树概率。幼杉在低龄位置的选择概率为 36%，其余位置仍保留 10% 下限，补足成熟树下方的冠层；不是将更多树木塞进原有空隙。家族选择按完整树形执行：同一 `variant` 下所有材质部件共享位置、朝向、缩放和地形法线，不把不同树形的树干、枝条和叶片混成一棵树。相邻区域的尺度与形态有低频变化，保留既有种植间隙、道路避让和桥头通行空间。

发布后的源内容独立回放确认 **386 个树木锚点与旧地图完全相同**，同家族所有部件变换一致。实际分布为幼杉 **67**、成熟 B 杉 **116**、成熟 C 杉 **117**、阔叶树 **86**，对应约 17.36%、30.05%、30.31%、22.28%。总计 **1,391 个材质部件实例**，旧图为 1,158；新增的是分件与形态差异，树木仍为 386 棵。

近桥成熟杉树缩放上限为 1.06，阔叶树为 1.95；较高树冠留给远处台地。原 manifest 未声明 `variant` 时仍按旧单树家族放置全部材质部件。新增可选字段只服务离线编排，已导出的原生地图不需要在打开时再次读取 `runtime.json`。

## 素材准备与几何边界

`scripts/prepare-terrain-showcase-forest.py` 在原有地表、岩石、草和蕨类准备结果上替换树木原型。准备前验证锁定源文件；未变化的岩石、草、蕨模型继续校验并引用原有字节。输出文件使用内容哈希命名，全部树族准备成功后才发布新的 `runtime.json`。

每棵树以真实活干底部上方 5cm 的截面中心定义水平枢轴，不再用枝冠包围盒中心推断干轴。材质拆分之前统一调整枢轴，所有分件保留同一坐标系。运行模型使用源照片的颜色、法线、粗糙度和 UV；RGB 与独立线性 alpha 预合成为 RGBA，叶片通过 alpha mask 表现。Blender 中的程序树皮混合、透射和位移并未完整烘焙，因此不能把运行材质称为作者 Blender 渲染的逐像素复现。

杉树针叶卡保留作者选定 LOD 的完整几何，木质网格在明确三角预算内简化。当前候选整树三角数为幼杉 14,654、成熟 B 杉 44,649、成熟 C 杉 18,838、阔叶树 69,718；这些是准备结果，不是画面或性能验收。

阔叶叶片采用约 60k 三角的 collapse 候选，多视角 CPU alpha 对照中最差源覆盖保留率为 **86.42%**，仍存在可测覆盖损失。保边界的另一减面方法已被拒绝，不能把此候选称为源覆盖无损或“96% 检查通过”。实际引擎同机位对照见本页图片，覆盖损失仍是后续美术优化的限制。准备工具不是通用运行时树木 LOD、风动画或植被淡入系统。

从仓库根目录复现准备流程；首次使用独立缓存，避免将候选写入手工修改过的目录：

```powershell
$assets = "E:/3dgs/output/myth-terrain-forest-20261018/assets"
$blender = "E:/blender/blender.exe"

# 固定锁定清单下载，并核对源文件。
python scripts/fetch-terrain-showcase-assets.py $assets

# 新缓存先准备地表、岩石、草蕨及旧树基线。
& $blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python scripts/prepare-terrain-showcase-assets.py -- $assets
if ($LASTEXITCODE -ne 0) { throw "Base asset preparation failed" }

# 从完整基线派生四树形；已有保留基线时可显式指定 --baseline-runtime PATH。
& $blender --background --factory-startup --disable-autoexec --python-exit-code 1 --python scripts/prepare-terrain-showcase-forest.py -- $assets
if ($LASTEXITCODE -ne 0) { throw "Forest preparation failed" }
```

`E:/...` 为本机缓存示例，其他机器可改为自己的独立目录，并指定已安装的 Blender。源文件与派生 runtime 文件留在缓存；地图导出完成后，完整原生地图包通过相对引用携带所需资源，打开时不依赖此缓存。

## 树干碰撞与原生地图

每个新家族明确导出一个 `tree-{variant}-trunk` 槽，指向真正的活干木质材质网格。角色和第三人称相机对该原型注册实际运行几何的三角形，而非将树冠 AABB 视作实心，也不再用树高比例推算所有树干的碰撞宽度。被作者划入这个活干分件的木质枝条也参与碰撞；其余叶卡和未注册木质分件不自动成为障碍。

`-trunk` 是本示例的显式注册约定，随已有 prototype binding slot 和几何保存进 `.mythscene` 及其资源；无需修改引擎地形文件格式，也无需额外携带外部碰撞元数据。旧地图中的 `tree-0` 继续使用原有简化树干盒，不能把旧盒验证结果当作新源三角碰撞的验证。

几何 AABB 只用于空间索引、候选查找和覆盖边界。新树的近地接触检查须瞄准真实干轴附近，读取所选原型三角形验证正常输入路径是否接近陡直表面、胶囊是否保持净空。圆干引起的真实绕行滑动属于正常响应，不能沿用方盒必须停在中心前的判据。此检查验证源几何的注册和变换，不构成对核心碰撞算法的独立数学证明。

HF、P8 桥面与 P6 树干碰撞继续独立流送；未知覆盖使移动事务保持，不能将尚未加载的树干当成空气。树冠叶片保持非阻挡，也没有新增水体游泳、浮力或逐脚 IK。

直接打开本机已导出的新版地图，或进入第三人称角色模式：

```powershell
$map = "D:/myth/output/maps/CedarCrossingMixedForestV2/CedarCrossing.mythscene"

# 原生地图预览或第三人称操作，二选一运行。
cargo run --release --example terrain_showcase --features terrain,scene-io -- --map $map
cargo run --release --example terrain_showcase --features terrain,scene-io -- --map $map --play
```

如需从素材重建，使用新的输出目录；已有同名场景文件时导出器会拒绝覆盖：

```powershell
$assets = "E:/3dgs/output/myth-terrain-forest-20261018/assets"
$rebuildFolder = "D:/myth/output/maps/CedarCrossingMixedForest-Rebuild"
cargo run --release --example terrain_showcase --features terrain,scene-io -- --headless --assets $assets --export-map $rebuildFolder --output .local-showcase/forest-rebuild
```

旧 `CedarCrossing` 包和混合林首版继续保留。移动或交付新版地图时须复制整个 `CedarCrossingMixedForestV2` 文件夹，不能只复制 `.mythscene`。示例宿主的空气透视 pass 仍不属于地图内序列化的标准效果，编辑器预览与示例远山雾感可能不同。

角色由示例宿主另行加载，不写入这个地图包。没有本机 Erika 资源时会尝试加载本机另行准备的 Traveler。角色模型不随 Git 源码或森林地图分发；新检出工程需按[地形展示场景](./terrain-showcase)中的脚本准备 Traveler，或用 `--character PATH` 指定已有角色。Erika 的准备方法见 [Erika Archer 角色与连续动作](./terrain-showcase-adventurer)。

## 行走与跑步节奏

角色默认目标速度改为 **行走 1.75m/s、跑步 6.0m/s**。速度作用于正常胶囊控制器，仍经过加速、转向、地形与障碍碰撞；这些是平地稳定运动的目标值，不能表述为任意一帧或任何地形上的实测速度。

角色模式下，按一次左或右 **Shift** 切换走/跑，松开保持当前选择，再按一次切回；默认从走路开始。**R** 重置出生点时同时恢复走路。设置面板打开或角色输入失效时不会响应切换；自由飞行模式的 Shift 仍是按住加速。

Erika 资源本身的测量参考保持约 1.087757m/s 和 4.415978m/s，原 GLB 与动作片段无需因体验调速而重制。地面动画按真实水平速度和测量步幅推进，因此目标匀速下行走节奏约为原来的 **1.609 倍**、跑步约 **1.359 倍**，走跑切换继续共用步态相位。起跳、Falling Idle 和完整落地恢复仍采用各自原生 **1×** 时间，不随地面加速一起压缩。

可显式改变目标值做对照；参数要求有限正数，范围 0.1–12m/s，跑速须高于走速：

```powershell
$map = "D:/myth/output/maps/CedarCrossingMixedForestV2/CedarCrossing.mythscene"

# 本轮默认节奏。
cargo run --release --example terrain_showcase --features terrain,scene-io -- --map $map --play --walk-speed 1.75 --run-speed 6

# 对照原 Erika 源步态参考速度。
cargo run --release --example terrain_showcase --features terrain,scene-io -- --map $map --play --walk-speed 1.087757 --run-speed 4.415978
```

加速地面动画不等于已经消除滑步；当前仍无逐脚 IK 或锁脚。动作自然度应结合连续引擎画面、实际控制器速度与操作观察，不能只依据 `time_scale` 或关节变化认定通过。

## 验证与结果记录

本机 `E:/3dgs/output/myth-terrain-forest-20261018/forest-map-audit.json` 记录新旧地图源内容回放、家族计数与三个机位的重新打开结果，386 个锚点保持不变。新版 `.mythscene` 的 SHA-256 为 `e2d59f6e4ec6595d8052d2d1156d4fd660033c229191d2469d71c8684841fcf3`。

### 当前速度与切换的连续路线

<video controls playsinline preload="metadata" src="/videos/terrain-erika-brisk-locomotion.mp4" style="width:100%"></video>

以上为新混合林中的实际引擎连续录像，覆盖当前 1.75/6.0m/s 目标速度、走跑切换、移动跳跃与完整落地恢复。独立编码核对为 1600×900、30fps、382 帧、12.733333 秒，共 7,705,619 字节；SHA-256 为 `c83342978b4f605c025e3716795cf7ba2a05995d2352ce70c2cf992b10000410`。另抽取 12 个解码帧与对应 PNG 对照，最大单帧平均 RGB 误差为 2.4123/255；压缩影片供连续观感检查，原始 PNG 保留细节。

最终报告为本机 `E:/3dgs/output/myth-terrain-forest-20261018/forest-locomotion-v3/locomotion-validation.json`：**64 项通过、0 失败、0 跳过**，共 3,754 个显示帧、400 张 GPU 回读图。30/60/120Hz 三组均检查实际位移速度、地面动画时钟及完整起跳、空中、落地时钟。60Hz 稳态路线按真实 feet 路程除以时间测得行走 **1.7502868m/s**、跑步 **5.9997555m/s**，地面动作时钟分别约为源动作的 **1.6086952× / 1.3585841×**；起落片段仍保持原生 1×。

四项 Shift 检查经过正常引擎 Input 路径：同时按左右 Shift、持续按住及重复 Pressed 只切换一次；释放后持续 W 仍跑；再次按右 Shift 并释放恢复走；失焦按下、按住时恢复焦点及同帧失焦/恢复边界不误切换。它们使用引擎注入，**不是系统键盘操作验收**；旧版本用户的三次实际移动起落也不能代替当前开关模式的系统操作。

本轮共享行走控制器的定向检查 **16 项通过**，安全出生点搜索的碰撞包装层修复已独立提交为 `e47c2fdc`：初始重叠直接拒绝该候选，避免组合碰撞的恢复过程额外查询预先申请范围之外的位置。它与实际地图碰撞路线分属不同验证层，不是任意地形、长期试玩或动作自然度的人工验收。

### 新树干移动碰撞

最终报告为本机 `E:/3dgs/output/myth-terrain-forest-20261018/forest-collision-v4/play-validation.json`：**39 项通过、0 失败、0 跳过**，共 3,951 个显示帧和 39 张实际引擎图。选定成熟杉树与阔叶树均观察到源三角接触和绕干滑动，整条记录中胶囊与所选源表面保持净空；两者分别记录 38/43 个源接触帧、29/30 个带 SLID 的接触帧，源表面重叠帧均为 0。判据同时要求绕过实际 0.5–1.5m 干截面及胶囊余量，不能仅靠离开中心线就认定成功。

`occupied-spawn-rejection-holds-and-next-candidate-recovers` 专项观察到第 3,406 帧真实 `SpawnOutcome::Rejected`，本次 reset 后、更新前的可观察控制器字段，以及已有动画 action、模型放置和相机均保持；位移、事件和接触数为 0，角色未出生并保持 Pending。该证据不声称独立观测了控制器私有累加器。相同候选搜索随后在第 3,412 帧取得 Ready，证明合法拒绝未锁死后续安全候选。

被树枝占据的出生胶囊应按类型拒绝该候选，不应标成碰撞 provider 故障；本轮没有忽略错误字符串。全局检查同时严格核对 `player.last_error` 与 `collision.last_error`，真正的数据、覆盖或查询故障仍导致验证失败。以上为指定树木和路线的实际碰撞适配验证，不等于整张森林逐树人工试玩，也不采用此前失败候选的检查数字。

### 桥头、高落差与相机体验

本机 `E:/3dgs/output/myth-terrain-forest-20261018/forest-experience-final/play-validation.json` 为 **58 项通过、0 失败、0 跳过**，共 3,870 个显示帧、61 张实际引擎图，`failure:null`。路线覆盖六个桥头静止站位与可变帧时间、桥上跳跃、临近落地转向、30m/70m 场景下落及原生 1× 落地时钟；相机覆盖桥拱遮挡时缩短、畅通后平滑恢复、缺页期间完整保持、保持角色状态不变及球形终点净空。全局 player、collision、camera 错误均为空。这是当前地图与速度下的引擎输入路线，未冒充系统键盘操作或 FPS 测量。

Release 最小 `terrain` feature 检查与完整示例构建均成功且无编译警告，记录在本机 `release-minimal-final.log`、`release-full-final.log`。性能计时字段 `last_timing` 及其初始化仅在 `rdg_bench_support` 启用时编译，修复最小 feature 下的未使用警告。

```powershell
$map = "D:/myth/output/maps/CedarCrossingMixedForestV2/CedarCrossing.mythscene"

# 保存原生地图内相机的实际引擎 PNG 和流送状态。
cargo run --release --example terrain_showcase --features terrain,scene-io,rdg_bench_support -- --map $map --headless --output .local-showcase/forest-map-captures

# 连续走跑、移动跳跃和完整落地恢复。
cargo run --release --example terrain_showcase --features terrain,scene-io,rdg_bench_support -- --map $map --locomotion-capture --headless --output .local-showcase/forest-locomotion

# P6 障碍物、正常移动与碰撞路线。
cargo run --release --example terrain_showcase --features terrain,scene-io,rdg_bench_support -- --map $map --play-capture --headless --output .local-showcase/forest-collision

# 桥头、相机与高落差体验路线。
cargo run --release --example terrain_showcase --features terrain,scene-io,rdg_bench_support -- --map $map --experience-capture --headless --output .local-showcase/forest-experience
```

自动路线通过引擎 Input 注入按键，不代替系统键盘操作；GPU 回读与诊断写盘区间不用于声称 FPS 改善。新树形的材质、几何和裁剪开销也需要单独观察，保持株数并不保证渲染成本相同。上述结果使用本轮独立输出目录、当前地图哈希及原始图片，不沿用历史通过数字。

角色素材、导入保真与先前六动作的边界见 [Erika Archer 角色与连续动作](./terrain-showcase-adventurer)，画质配置与 FPS 测量方法见 [画面设置与帧率观察](./terrain-showcase-settings)。
