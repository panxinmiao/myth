# 地形系统设计

状态：**P9 固定 profile 验证完成的设计规范**。设计日期：2026-10-18。设计时源码基线：`945a9295480a69a410e88957a07702bda08004df`。各阶段实现与当前支持边界见 [P0–P2 记录](/zh/architecture/terrain-p0-p2-validation)、[P3–P5 记录](/zh/architecture/terrain-p3-p5-validation)、[P6–P8 记录](/zh/architecture/terrain-p6-p8-validation)和 [P9 记录](/zh/architecture/terrain-p9-validation)。

本文定义 Myth 面向大世界、流式加载和丰富地表内容的地形系统。P0–P2 建立文件、构建与可见切片；P3–P5 新增权威查询与角色碰撞、预算流式、正式 extraction、受支持参与者的原点事务和四层 PBR 材质；P6–P8 新增独立草石树、持久状态、可恢复编辑与增量构建、道路河流及独立几何。P9 已用真实 2/16/64 km 数据包完成最终 schema 3 固定预算矩阵，64 km 中央与末端也完成同源码的独立工作流；HF 重载性能诊断、内存工作区、共享材质和预算选择修复均有记录。可选细化受限时保留完整平衡覆盖并报告降级，强制覆盖不足仍明确失败。该规模配置为 N=256、单 ground 层、无方向光阴影和原子 LOD，覆盖的是实际运行路径；丰富地表内容由独立场景验证，不等于全域每个位置、任意内容密度或 64 km 全植被商业地图已验证，也不代替人工美术、用户验收。下文的目标架构不等于全部能力已完成，实测范围以 [P9 验证记录](/zh/architecture/terrain-p9-validation)为准。

配套文档：[文件格式草案](/zh/architecture/terrain-format) · [分阶段实施计划](/zh/architecture/terrain-roadmap)。中文三篇文档共同构成此设计的权威版本。

## 1. 目标与范围

最终目标是：玩家能够在连续的大型地表移动；远处保留地貌轮廓，近处具有足够的几何与材质细节；高度、材质、植被和碰撞根据各自需求加载；编辑与更新局部区域无需重写整个世界。

采用 **规则 Heightfield + 多分辨率数据页 + 独立地表内容层**。高度场描述 XZ 平面上单值的 Y 高度。洞穴内壁、悬挑、桥梁、建筑和水面通过独立场景几何组合。地形洞口用于移除基础地面，不负责自动生成洞壁。

| 层次 | 必须具备的能力 | 边界 |
| --- | --- | --- |
| 地形表面 | 高度、洞口、基础拓扑、法线与空间查询 | 同一水平位置只有一个基础高度 |
| 地表外观 | 多材质混合、独立权重分辨率、远景与近景表示 | 视觉材质不自动决定摩擦或通行规则 |
| 地表内容 | 草、树、石、道路、河流及区域分布数据 | 独立资源、粒度、加载距离和身份 |
| 世界组织 | 稳定区域位置、多加载源、远景覆盖与局部驻留 | 地形不是完整的世界对象或存档系统 |
| 制作 | 导入、编辑、增量构建、校验、可恢复发布 | 编辑器不成为唯一运行时解码入口 |

首个实现不要求体积地形、全自动侵蚀、联网地形修改、球面行星或完整虚拟纹理系统。文件 v0.1 表达有限矩形地址域，目录完整，实际覆盖中的空缺由 OUTSIDE 明确编码；有明确容量上限，不宣称无限世界。物理稀疏索引以后单独版本化。运行时地形破坏通过后续修改层接入，不能隐式修改不可变发布包。

## 2. 当前架构与接入位置

以下路径相对仓库根目录，基于文首提交核对。

| 当前事实 | 源码入口 | 设计含义 |
| --- | --- | --- |
| 场景采用右手系、Y 向上；Transform 和渲染相机主要使用 f32 | `crates/myth_core/src/transform.rs`、`crates/myth_scene/src/camera.rs` | 地形局部为 XZ 网格；大世界需要新增高精度定位与局部原点机制 |
| CPU 资源经类型化 Handle 和 AssetStorage 管理 | `crates/myth_resources/src/handles.rs`、`crates/myth_assets/src/storage.rs` | Terrain 使用同层句柄，保留精确 allocation identity 与内容版本 |
| AssetReader 有异步、本地/HTTP、精确 Range、有界读取和取消 | `crates/myth_assets/src/io.rs` | 复用读取机制；调度、页缓存和地形依赖闭包仍需新增 |
| Gaussian 有专用流式管理与提交事务 | `crates/myth_assets/src/mgs.rs`、`crates/myth_render/src/graph/gaussian_render_domain.rs` | 可以参考生命周期，不把 Gaussian 的页或表示类型变成地形前置依赖 |
| Scene 有独立组件 storage 和 mutation journal | `crates/myth_scene/src/scene.rs`、`crates/myth_scene/src/mutation.rs` | 新组件必须覆盖增删、代际、脏标记、游标确认和恢复扫描 |
| Scene IO 保存逻辑资源 ID、相对 URI 和节点组件 | `crates/myth_scene_io/src/assets.rs`、`document.rs`、`runtime.rs` | 保存地形引用和材质绑定，不内联全部高度或当前驻留页 |
| 当前 Image 仅含 RGBA8、RGBA16F、R8 | `crates/myth_resources/src/image.rs` | 高度是独立标量资源；不能宣称现有 Image 已支持 R16 高度上传 |
| Render extraction 的普通项面向 Mesh | `crates/myth_render/src/graph/extracted.rs` | 初版可使用内部 Mesh 适配；正式地形需要独立 extraction/prepare 数据 |
| 角色碰撞 trait 与具体几何表示分离 | `crates/myth_resources/src/character_collision.rs` | 增加地形适配器；未取得完整覆盖时返回 Unavailable |
| 编辑器已有隔离文档事务导入 | `demo_apps/editor/src/assets/gaussian/import.rs`、`src/project/assets.rs` | 复用先构建候选、成功后替换的模式，补齐依赖收集与重定位 |

设计时尚无地形实现。P2 的内部 Mesh 适配保留为原型；正式运行入口已由 P4 的 renderer-owned 驻留替代，原点迁移的参与者与明确拒绝项见[运行指南](/zh/guide/terrain-runtime)。已有 Gaussian 流式、局部 f64 碰撞计算、Range 读取不能分别等同于完整地形驻留、大世界坐标或可玩的地形系统。

## 3. 模块与依赖方向

```mermaid
flowchart BT
    T["myth_terrain：纯 CPU 数据与算法"]
    R["myth_resources：资源、句柄、查询适配"] --> T
    S["myth_scene：地形实例与变更记录"] --> R
    A["myth_assets：读取、解码、CPU 驻留"] --> T
    A --> R
    A --> S
    G["myth_render：GPU 驻留与绘制"] --> A
    G --> S
    I["myth_scene_io：持久引用与绑定"] --> A
    I --> S
    E["编辑器与构建工具"] --> I
    E --> T
```

箭头表示依赖方向，图中省略现有公共依赖。

| 模块 | 拟议职责 |
| --- | --- |
| `myth_terrain`（新增） | schema、页地址、校验、二进制 codec、纯 CPU 采样/求交、LOD 与误差计算；只依赖数学、序列化、压缩和摘要库 |
| `myth_resources` | `TerrainHandle`、不可变 `TerrainAsset` 描述、查询快照，以及现有 `CharacterCollisionQuery` 的适配 |
| `myth_assets` | `TerrainStreamManager`、AssetReader、异步任务、CPU 缓存、请求代际、pins、预算与统计 |
| `myth_scene` | `TerrainInstance`、资源与材质槽绑定、可见性、阴影配置及 mutation authority |
| `myth_render` | 地形抽取、可见/LOD 选择、GPU 页与法线缓存、接缝、各渲染路径及提交后的驻留发布 |
| `myth_scene_io` | 地形资源与实例 DTO、URI 重定位、依赖收集、版本迁移、保存事务 |
| `myth_app` / 应用 | 帧阶段协调、加载源、玩家移动门控、世界原点变更事务 |
| 编辑器 / `xtask` | 导入、构建、编辑事务、预览、撤销与可复现验收场景 |

`myth_terrain` 不依赖 `myth_resources`、`myth_assets`、Scene、renderer 或 wgpu。`CharacterCollisionQuery` 在 resources 中，由 resources 的 wrapper 实现；不能为复用该 trait 造成 `resources → terrain → resources` 循环。

当前通过可选 `terrain` feature 按 crate 依赖逐层转发，不借 `3dgs` 间接启用。保存场景时同时启用 `scene-io`。没有启用地形的应用不承担地形驻留初始化成本。

## 4. 数据权威与身份

```mermaid
flowchart LR
    S["制作源：最高精度高度、覆盖、权重、制作规则"] --> C["确定性构建器"]
    C --> P["不可变运行包：索引与多 LOD 页"]
    P --> CPU["CPU 页快照"]
    CPU --> GPU["GPU 驻留与绘制"]
    CPU --> Q["碰撞与采样"]
    W["独立游戏状态：砍伐、采集、机关"] --> INST["地表实例呈现"]
    P --> INST
```

- **制作源**保存可编辑事实。高度/覆盖/权重是规则网格的权威数据；样条和程序化规则是明确的上游输入，须定义应用顺序。
- **运行包**是某次构建的不可变结果。运行时以该包的 LOD0 表面为查询权威，粗层只改变视觉近似；不能把粗页反写为制作源。
- **运行缓存**包括 GPU 纹理、法线 halo、查询加速结构、选择列表及历史帧状态，允许丢弃和重建。
- **游戏状态**记录可交互实例的变化。卸载资源不得恢复已砍树木或重置采集记录。

`dataset_id` 是逻辑地形身份；`revision_id` 标识一份完整发布快照；`grid_id` 标识网格/量化参数契约；`build.source_root_sha256` 与构建配方解释产物来源。运行时 allocation identity、公开 asset version、页内容摘要、请求 generation 各有作用，不能互相替代。

页缓存键至少包含资源 allocation identity、revision 和 PageKey；GPU 缓存再包含设备代际和实际布局。重载同 URI、复用同 slot、取消后晚到的数据均不能覆盖新资产。每次到页不替换整个 TerrainAsset；源身份与驻留变化独立跟踪。

Scene IO 保存地形 URI、预期 revision、实例位置和材质槽到已有 `AssetId` 的绑定。根 `layers[].material_slot` 只是可移植槽名，CPU 格式层不解释 Scene IO 的 MaterialDocument。导入器可以显式创建默认材质和绑定，不能依赖当前进程 Handle。P2 将场景格式升级到版本 9，并保留旧版迁移；运行时生成的地形 Mesh 子树不进入作者场景快照。

## 5. 空间、粒度与大世界坐标

| 单位 | 含义 | 推荐初始值，非性能结论 |
| --- | --- | --- |
| Cell | 基础四边形，两个固定三角形 | 边长 1 m，可配置 |
| Tile | LOD0 的固定网格区域 | 256 × 256 cells，257 × 257 samples |
| Height Page | 某 LOD 的独立高度页，始终 N × N cells | LOD L 覆盖 `2^L × 2^L` 个基础 Tile |
| Region | 包装、局部索引及保存粒度 | 8 × 8 基础 Tile，可配置为 2 的幂 |
| Render Patch | 裁剪、接缝和绘制单位 | 可从 32/64 cells 起步，独立于文件包装 |
| 内容 Cell | 草、树、道路等子系统的分布/加载粒度 | 由内容层定义，与地形网格保持可计算的空间关系 |

地形采用统一 XZ 网格、Y 向上、米制单位。页位置来自整数地址，负坐标使用 floor division。全局整数索引先做有界、溢出检查；先减去局部运行原点，再转换为 f32。不可先把巨大世界坐标转为 f32 再相减。

大世界模式下，同一连续数据集共享轴向、间距和量化步长；Region 不能自行旋转、缩放。首版 TerrainInstance 只支持平移，世界定位由高精度锚点管理，任意父级旋转/缩放明确拒绝。独立小地形的旋转支持以后另行定义，不隐含改变重力、邻接或采样语义。

原点迁移是应用帧边界上的事务，覆盖相机、地形、普通 Mesh、Gaussian、灯光、地表实例、碰撞快照及粒子等参与者。前帧矩阵、motion vectors、TAA 历史必须一致更新或显式失效。磁盘键、采集 ID 和异步任务身份不随原点改变。多人或多相机相距很远时需要多个局部视域；首版限制为一个活动物理原点，不能承诺任意跨度的多视图精度。

需要新增稳定位置权威：大世界根节点使用高精度 `WorldAnchor`，子节点继续保存局部 TRS；根节点 rebased f32 translation 是派生值，不能同时作为另一个独立可编辑的全局位置。场景保存捕获锚点与局部作者坐标，不直接固化 rebased Transform；现有 `capture_scene` 的 Transform 保存路径必须相应扩展。行为、WorldMarker 的独立世界坐标、粒子、控制器和世界空间材质需要通过锚点转换或原点事件协议接入，不能假设移动根节点自动处理全部参与者。

每次原点迁移增加 `origin_epoch`。包含局部位置的查询结果、异步拾取和 GPU readback 必须带 epoch；旧结果要么经明确变换转换，要么拒收。全局页 key 不因 epoch 改变而重新下载。迁移后保存并重载仍处于相同全局位置，是大世界阶段的必要验收。

高度使用统一垂直量化步长与有符号整数基值，页内保存 u16/u32 差值。共享样本比较重建后的整数高度，跨 Region 也一致。高差超过某编码范围时升级编码或拒绝构建，不静默截断。详细公式见格式文档。

## 6. 多分辨率、接缝与洞口

以嵌套采样的高度金字塔作为 v0.1 基础。LOD0 是精确运行表面；LOD L 的样本来自基础网格间隔 `2^L` 的同一全局样本。各粗页可以独立解码，不依赖精细页或其他页的压缩字典。

运行时使用视锥、屏幕空间几何误差和距离滞回选择覆盖集合。页索引保存可靠的高度包围范围、几何误差和覆盖不确定范围。粗页几何误差相对已量化的 LOD0 三角表面计算，初次导入量化误差单独记录。误差需要计算或保守性依据，不能把未说明的经验值当作可靠界限。

选择集合应形成无重叠的有效覆盖；父页只有在替代它的子覆盖及必要邻接数据可用时才能退出。相邻可见高度层级初始限制差值不超过 1。渲染器通过固定边界拼接索引及连续过渡处理 T 接缝，深度、颜色、法线和阴影必须使用同一表面决策。skirt 可以用于临时诊断，不能成为掩盖碰撞/可见接缝的验收依据。

覆盖数据区分四种情况：实体、作者洞口、数据集外部、粗层混合。粗层只有覆盖范围内全部基础单元都是实体时才绘制；混合单元保守省略，不能填洞。这会在远景扩大洞口或收缩地形边缘，必须报告 `coverage_error_m` 并限制其投影范围。这个值度量被省略混合区域的空间不确定范围，不是粗细表面的 Hausdorff 距离；细长实体可能在粗层完全消失。近处、玩家活动区和编辑拾取要求精细覆盖。若受预算限制无法达到要求，保持加载状态或限制进入，不能宣称精确洞边界已经可用。

这项取舍避免同时承诺“规则粗网格、精确细洞轮廓和任意低成本远景”。以后可加入独立洞边界几何，但属于新增表示和 codec。

共享高度并不自动保证共享法线。法线需要相邻基础样本/相同 LOD 的 halo，缓存身份包含相关邻页内容摘要。尚无邻居时使用版本化的单边估计并标记暂态；正式画面验收要求邻域到齐。权重、宏观颜色和植被采样也应定义各自的边界过滤。

## 7. 流式生命周期与预算

资源状态至少区分：未请求、排队、读取、解码、CPU-ready、GPU 上传待提交、GPU-ready、失败，以及已声明为空/在数据集外部。取消是任务状态，缺页不是地形内容状态。

```mermaid
flowchart LR
    D["需求与依赖闭包"] --> Q["优先级队列"]
    Q --> IO["Range 读取"]
    IO --> C["校验与解码"]
    C --> CPU["CPU-ready"]
    CPU --> U["有预算上传"]
    U --> S["提交成功"]
    S --> V["发布 GPU-ready 覆盖"]
```

需求源包括相机、角色碰撞、编辑器笔刷/拾取和传送预热。视觉以相机为主，碰撞以角色完整 sweep/overlap 覆盖为主；视锥剔除不能卸载角色脚下碰撞。

| 预算 | 必须计入 |
| --- | --- |
| I/O | 并发、在途字节、请求次数、合并读取放大、失败重试 |
| CPU | 压缩缓冲、解码结果、工作区、索引、pins、查询加速结构 |
| GPU | 高度/权重/法线纹理、绘制缓存、上传暂存、仍被提交工作引用的退役页 |
| 每帧 | 解码任务启动量、上传字节/次数、生成实例和激活成本 |

加载距离小于卸载距离，避免来回抖动。优先级考虑运动方向、预计到达时间、误差与必须保留的碰撞覆盖。预算不足时优先减少视觉细节，不能驱逐正在查询或提交中的 pinned 页。预算也可能无法满足最小需求，此时需要显式报告并停止细化/门控移动，不能假装硬上限仍成立。

请求携带 source identity、revision、request generation；取消之后仍校验代际。失败采用有界重试和退避，保留已验证的旧覆盖，提供可见错误状态。GPU-ready 只能在上传/资源绑定成功且相关 GPU 工作提交后发布；退休资源等 fence/提交生命周期允许后再复用。

缓存淘汰分别管理 CPU、GPU 和查询 pins。统计索引常驻与 payload 常驻，不能只报告后者。地图扩大时索引允许随数据集增长，但 payload 应主要取决于可见范围、活动区域与预算。HTTP Range 被忽略时遵循现有读取策略，默认不悄悄退化为全包下载；仅允许显式、有体积上限的降级。

## 8. 渲染接入

第一条可见路径可把已驻留页转换为普通 Geometry/Mesh，验证坐标、holes 和 PBR。生成 Mesh 是内部适配缓存，不写入作者 SceneDocument，也不产生第二套可编辑地形真值。

正式路径新增 `ExtractedTerrainInstance` 与 renderer-owned 地形状态。抽取只捕获一致的实例、源身份和配置；不能在后续绘制中重新打开变化中的 Scene 来补读部分状态。Scene storage generations、mutation journal、remove-node cleanup 与 untracked mutation fallback 必须同步扩展。

| 渲染消费路径 | 要求 |
| --- | --- |
| Opaque / PBR | 统一材质层和最终几何位置；参与现有光照 |
| Depth / normal / motion prepass | holes、LOD 过渡和原点迁移与颜色路径一致 |
| Directional / spot shadow | 洞不投射被移除表面的阴影；阴影需求可独立扩展驻留 |
| BasicForward | 单独验收基础路径，不假设 HighFidelity 的屏幕空间资源存在 |
| Gaussian 遮挡 | 地形进入正确的不透明深度，维持现有混合场景遮挡关系 |
| 拾取与调试 | 区分视觉 LOD 命中和权威 LOD0 查询，暴露质量与 revision |

GPU 高度可采用整数纹理或 buffer，再按统一公式还原。是否增加通用 Image 格式、使用专用页池、以及目标设备对纹理布局的支持，应在实现和设备测试中确定。不能将运行磁盘的 u16 直接解释为色彩纹理或经过 sRGB 转换。

材质从现有 Physical/PBR 能力组合起步：基础颜色、法线、粗糙度等通道在正确颜色空间混合；法线混合需重归一化。大尺度颜色、细节法线、坡度/高度规则、手绘权重分开描述。纹理 UV 以稳定地形坐标计算，不能随 floating origin 漂移。权重文件允许较多层，首版 renderer profile 限制活跃层数；超预算必须明确拒绝或执行可报告的离线裁减，不能默默丢层。

远景使用降采样权重/宏观外观，近景增加细节纹理。虚拟纹理、bindless 和 GPU-driven 散布作为性能候选，不是 v0.1 文件语义的前置条件。

## 9. 碰撞、查询与导航

`myth_terrain` 提供不依赖场景的基础三角表面采样、射线求交和空间范围计算。`myth_resources` 适配 `CharacterCollisionQuery`，以不可变、固定 revision 的 LOD0 快照提供胶囊 overlap/cast。只完成 `sample_height` 不等于完成角色碰撞。

当前视觉 Mesh raycast 不提供通用 Mesh 胶囊碰撞，现有角色查询也不是自动的多 provider 组合器。P3 需明确新增最小组合查询及一个独立 collider provider：cast 选择最早命中，相关 provider 任一覆盖不可用就传播 Unavailable；重叠恢复采用有界迭代并复检所有 provider，无法收敛时明确失败。可见 Mesh 必须显式绑定 collider 才可站立，P8 再扩展桥面/洞壁所需的几何支持。

- 渲染基础网格、CPU 高度和碰撞统一三角剖分。不能一处双线性插值、另一处按两个三角形插值。
- 跨 tile 的 sweep 先获取完整覆盖并 pin；接触边界时包含两侧，不能仅查询终点或中心 tile。
- holes 移除基础单元的两个三角形。洞内是否有其他碰撞由组合场景查询决定；不能把洞理解为世界范围内无碰撞。
- 声明的 OUTSIDE 只表示本数据集不覆盖；声明存在但未驻留/损坏/版本不符的数据返回 Unavailable。
- 角色碰撞不随相机 LOD 改变。导航以权威几何、holes、场景障碍和导航配置构建独立缓存，并记录完整依赖。

运行时提交地形编辑时，视觉、查询与附着内容通过修订快照协调切换；不能先改变脚下显示，再继续用无标识的旧碰撞。首版采用整次编辑事务提交，后续才讨论局部并行修订。

## 10. 地表内容与世界组合

| 内容 | 权威输入 | 运行表示与生命周期 |
| --- | --- | --- |
| 草、花、小碎石 | 分布/排除图、资源集合、规则版本和 seed | 近景实例或按规则重建；加载粒度小、独立预算 |
| 树木、大岩石 | 手工实例或稳定候选分布 | 模型实例、碰撞、LOD/HLOD；范围通常大于草 |
| 湿度、积雪、biome | 语义明确的空间字段/区域 | 材质或散布输入；不挤占隐含材质通道 |
| 道路 | 作者样条、宽度、纵坡和材料配置 | 构建时修改高度/权重，另生成道路/桥面几何 |
| 河流与湖泊 | 曲线/区域、水位、流向和资源引用 | 河床修改与水面分离；水体维护自身渲染/物理 |
| 洞穴与悬挑 | 独立 Mesh 或未来体积资产 | 与地表 holes 空间衔接；独立碰撞与导航 |

基础格式 v0.1 只定义高度、覆盖和权重 codec，其他内容通过空间关联的外部资源引用接入；其字节格式需要在对应阶段单独版本化。不能将“可引用”描述成“已支持植被或水模拟”。

程序化候选 ID 由数据集、稳定 layer ID、固定候选网格地址和 candidate slot 构成，避免使用加载顺序、数组下标或最终幸存点的排列。规则实现版本单独保存，改变规则时明确状态迁移策略；相同 ID 不应自动赋予变化后完全不同的对象。手工实例使用独立稳定 ID。

上述身份是资产内的 `ObjectId`。游戏存档使用 `WorldObjectId = TerrainInstanceStableId + ObjectId`，TerrainInstanceStableId 由场景/世界持久化保存，不能使用 NodeHandle。这样同一地形资产放置两次时，采集状态不会串到另一份实例；Save As/复制实例时也必须明确保留或创建实例身份。

装饰可以容忍经过说明的跨平台差异；可交互内容宜烘焙稳定实例并保存身份。承诺跨平台逐位生成一致之前，必须固定数值实现并实际验证。被砍伐/采集后的状态由游戏层按实例 ID 保存，源 seed、密度图和不可变运行包不被改写。

跨区道路/河流具有单一作者身份及空间范围，构建器裁出各区片段并统一端点；不能让两个 Region 各自猜测交接位置。边界草木的所有权按半开内容单元确定，查询/渲染可以跨边界引用，避免重复实例。

## 11. 制作、增量构建与发布

导入首先明确源单位、轴向、像素行方向、位深和高度范围；RAW/PNG/EXR 只是来源格式，不直接构成引擎地形契约。v0.1 规范化源以运行格式的 `source` profile 保存 LOD0 网格；后续编辑工程可以外置非破坏图层与样条，但每次构建必须具备可独立恢复的规范化源快照。

编辑通过全局样本地址修改高度与权重，边界副本不可独立编辑。笔刷事务记录受影响样本，撤销恢复权威数据；halo 只读。依赖失效范围包含邻页法线、父 LOD、几何/覆盖误差、材质降采样、碰撞、导航及受影响的散布输入。

构建顺序为：规范化输入 → 验证边界/拓扑 → 生成多级数据 → 验证页与依赖 → 写不可变分区文件 → 最后发布新根描述。只改一块时允许复用未变的分区文件；`revision_id` 属于根快照，容器不强制嵌入根 revision，避免每次发布把全部容器变成不同字节。

本地使用同目录临时根文件与原子替换；网络部署先上传不可变对象并确认可读，再切换根引用。旧根与旧对象保留到无读者/恢复引用，垃圾回收是单独操作。构建失败、断电、上传失败不得使已发布根指向半写入文件。

编辑器按现有隔离文档事务接入：构建候选、验证、实例化预览成功后，再替换活动文档。另补 ProjectAssetKind、扩展名识别、依赖收集、Save As、资源重定位和恢复包；不能只增加导入按钮。场景 snapshot 不保存驻留集合、队列、GPU ID、临时页或运动历史。

## 12. 决策、待验证项与验收边界

| 类别 | 本设计结论 |
| --- | --- |
| 现在固定 | 权威数据方向、整数网格、固定三角面、独立分区/页、可独立读取粗层、共享边界、未知/缺失/空的区别、稳定实例身份 |
| 推荐起点 | N=256、基础间距 1 m、Region=8×8 tiles、厘米级高度步长、相邻 LOD 差≤1 |
| 实测后调整 | 页池大小、预取距离、分区大小、上传预算、活跃材质层数、Patch 大小、CPU/GPU 绘制选择 |
| 后续专门设计 | 体积地形、运行时 delta 存档/网络同步、复杂水体、虚拟纹理、跨远距离多物理原点 |

格式可解析、离屏可见、稳定流式、角色可通行、制作流程可恢复和生产画面验收是不同层次。完整验收需真实窗口和端到端内容流程，不能只以截图、FPS 或 codec 测试通过代替。

验证数据、阶段依赖和完成定义见[实施计划](/zh/architecture/terrain-roadmap)。字节布局与验证规则见[文件格式](/zh/architecture/terrain-format)。

## 13. 资料与既有文档

外部资料用于核对行业实践，本文的尺寸、编码和模块边界是 Myth 的拟议设计，不是对其他引擎格式的兼容承诺。

- [UE Landscape Technical Guide](https://dev.epicgames.com/documentation/en-us/unreal-engine/landscape-technical-guide-in-unreal-engine)：共享边界与组件/LOD 粒度；其尺寸规则不直接照搬。
- [UE World Partition](https://dev.epicgames.com/documentation/unreal-engine/world-partition-in-unreal-engine)：世界分区与加载源。
- [UE PCG Generation Modes](https://dev.epicgames.com/documentation/en-us/unreal-engine/using-pcg-generation-modes-in-unreal-engine)：不同尺度的地表内容生成与分区。
- [Godot HeightMapShape3D](https://docs.godotengine.org/en/stable/classes/class_heightmapshape3d.html)：高度场的悬挑/洞穴表达边界。
- Myth：[场景持久化](/zh/architecture/scene-persistence)、[渲染路径](/zh/architecture/rendering-pipeline)、[Gaussian 架构](/zh/architecture/gaussian-runtime)、[流式碰撞](/zh/architecture/myth-collision-stream)。
