# 地表内容、道路河流与应用状态

本页对应 P6–P8 的实现接口。高度、覆盖和材质仍使用核心地形格式；草石树分布以及道路、河流、桥面、洞壁使用独立版本的外部资产。完整字段和限额见[地形文件格式](/zh/architecture/terrain-format)，阶段验收范围见[实施计划](/zh/architecture/terrain-roadmap)。

## 资源与作者身份

一个 terrain root 的 `content_refs` 可以同时包含多个 `myth.surface-content` 和 `myth.linear-content` 引用，当前均为 version 1。引用绑定 manifest 的 SHA-256、命名空间 UUID 和半开基础 cell 范围。manifest 再绑定各个不可变页的摘要、长度和空间地址。已知必需引用的缺页、损坏或加载失败会形成错误，不能解释为空内容。

每种草、石或树分布使用独立 `ContentManifest`，其 `kind`、`cell_span`、加载距离和预算彼此独立。例如草可以采用 8-cell 内容单元和 24 m 距离，树使用 32-cell 单元和 100 m 距离。一个 manifest 只能含同一 `ContentKind` 的 prototypes；它与 terrain 的几何 LOD、权重 LOD 和碰撞驻留互不替代。

作者与运行对象的身份分为三层：

| 身份 | 来源与用途 |
| --- | --- |
| `dataset_id`、`terrain_grid_id` | 内容必须与所绑定地形数据集、坐标网格一致 |
| `recipe.namespace` / `namespace` | 一个持久内容集合的非空规范 UUID；也是 root `content_ref.id` |
| `ObjectId` / 线性 `author_id` | 草石树使用 64 个小写十六进制字符的 SHA-256 ID；线性作者对象使用 UUID |

程序化 ObjectId 来自数据集、namespace、配方版本、稳定 rule ID、固定整数候选网格地址和 candidate slot。密度筛选、洞口筛选、最终排序和加载顺序均不参与编号。删除一项不会重排其他身份。手工实例使用独立作者 UUID，ObjectId 将其与 dataset 和 namespace 绑定。

游戏世界状态额外使用 Scene 中持久化的 `TerrainInstance.instance_id`。同源地形实例各自拥有状态，不能用 NodeHandle 或资源槽替代此 UUID。`TerrainInstance::new` 分配新 UUID；创建真正的第二份世界实例时使用新身份。从 Scene IO v11 起，场景文件同时保存实例 UUID 和内容绑定，正常保存、重载保留身份。复制和 Save As 需要明确区分“同一世界另存”与“创建独立世界实例”。

## 烘焙草、石、树

CPU 类型位于 `myth_terrain::content`，Myth facade 对应 `myth::terrain::content`。`ContentSource` 保存完整分布源；其中每个 `ContentSourceCell` 包含独立的密度 raster、排除 raster 及手工实例列表。

密度为 0–255 概率；排除值只有 0 和 1。`field_resolution` 决定单元内 raster 分辨率，与地形高度分辨率无关。规则指定稳定 rule ID、prototype ID、基础 cell 候选步长、每候选 slots、密度乘数、最小法线 Y 和缩放范围。候选抖动严格留在所属半开网格方块内，跨 Region 的单元不会重复生成对象。

烘焙从 LOD0 HGHT/COVR 读取固定三角面。坡面高度和法线不使用双线性替代，洞和 OUTSIDE 不生成程序化候选；放在洞或外部区域上的手工实例明确报错。手工 `offset_m[1]` 是相对地表的高度偏移，烘焙后页中的 Y 则是最终高度。

```rust,ignore
use myth::terrain::content::{bake_content, publish_content};

// source 是完整 ContentSource，terrain 是规范化 Dataset。
let baked = bake_content(&source, &terrain, previous_bake.as_ref())?;
let manifest_path = publish_content(&baked, &output.join("surface-content"))?;
let relative_uri = manifest_path.strip_prefix(&output)?
    .to_string_lossy().replace('\\', "/");
runtime.root.content_refs.push(baked.manifest.content_ref(relative_uri)?);
// 最后通过 cook::publish 发布 terrain root。
```

`publish_content` 先写不可变 hash 命名页，再写 manifest；底层使用同步后的临时文件和不覆盖已有对象的原子安装。发布 terrain root 时会重新验证 manifest/page 的长度和摘要、dataset/grid/metric/namespace 绑定，以及局部地表输入摘要。地形修改后沿用旧内容文件会被拒绝。

`bake_content` 可以接收前一次 `ContentBake`。缓存键包含该内容单元的密度、排除、手工实例、配方语义和实际局部高度/覆盖样本。一个 terrain 页内部的编辑不会仅因为“共用同一个文件”而使所有内容单元失效；共享边界样本修改会使真正依赖该样本的两侧单元失效。`rebuilt_cells` / `reused_cells` 是构建结果，可用于验证增量闭包。

配方的 `recipe_hash` 包含固定烘焙算法标识、namespace/version/seed、规则和 prototype 的稳定 ID、kind、binding slot、interactive 语义。它不包含局部密度输入，也不包含可重定位的 `resource_uri` 和加载距离。改变分布或迁移文件位置不会因此清空已采集状态；改变规则或交互语义则需要显式迁移。当前存档 API 对不兼容配方采取明确拒绝策略，不会自动把旧状态套给新规则。

## 绑定与渲染

`ContentPrototype.resource_uri` 是制作依赖引用；实际绘制资源由 Scene 的槽绑定提供。运行过程不会为每株植物创建作者节点或复制 Geometry。

```rust,ignore
instance.content_bindings.insert(
    "oak".into(),
    TerrainContentPrototypeBinding {
        geometry: oak_geometry,
        material: oak_material,
    },
);
```

绑定槽必须匹配 `ContentPrototype.binding_slot`。草石树当前使用静态、非 morph、无自带实例属性的 Geometry；每条烘焙记录形成一个内部绘制项，共享作者 Geometry/Material。这是 CPU 烘焙与共享资源路径，尚未实现 GPU 散布、专用植被实例批处理或树木 HLOD。

道路、桥面、洞壁、水面的 Geometry 来自线性内容页。它们复用同一个 `content_bindings` 的 material 槽；绑定中的 Geometry 不替换烘焙几何。生成 Geometry 由 Renderer 拥有，不写回 Scene 作者文档。卸载时同时撤销绘制和资产句柄，GPU buffers 等提交完成 fence 后退役。

`TerrainRenderConfig.content` 控制草石树开关、最大流数量、绘制数量、manifest 限额和驻留预算。`grass`、`rocks`、`trees`、`tree_shadows` 也用于隔离验证 overdraw、阴影与激活成本。`TerrainRenderConfig.linear` 控制独立几何的流数量、mesh/GPU 总预算和每帧上传预算。格式上限、单流 CPU 上限和 Renderer 总 GPU 上限不是同一个数值。

通过以下接口读取行为证据：

- `renderer.terrain_content_stats()`：各 kind 的绘制数量、阴影数量、压制数量、准备时间、独立驻留与 I/O。
- `renderer.terrain_linear_stats()`：活动、退役 GPU 字节、CPU 几何字节、每帧上传、作者 ID、独立 Region 驻留。
- `renderer.terrain_content_visible_objects()`：当前帧实例 ID、ObjectId、namespace 和交互标志。

加载请求不等于已激活。只有 `is_settled` 成立且没有错误，才能把当前配置记录为加载成功。缺绑定、未加载 Geometry/Material、超预算、来源替换和坐标帧错误均不得被视为空场景成功。取消请求完成排空前仍占用 stream 准入；调整驻留配置会重新绑定流。

## 采集状态与重启

`myth_app::TerrainContentState` 保存应用侧压制集合，不修改 terrain、分布图、seed 或不可变内容页。状态键由 `instance_id + dataset_id + namespace + recipe_version + recipe_hash` 组成，集合元素为 ObjectId。加载顺序和卸载不会改变它。

```rust,ignore
let limits = TerrainContentStateLimits::default();
let key = state.bind_manifest(instance.instance_id, &manifest, limits)?;

// 接收点击/采集结果时复核 captured.is_current(scene, assets)。
if captured.interactive && captured.is_current(scene, assets) {
    state.suppress(&key, &captured.object_id, limits)?;
    renderer.set_terrain_content_state(state.snapshot(&key)?)?;
    state.save_atomic(&save_path, limits)?;
}
```

重启后先加载状态文件，再 `bind_manifest` 并把 snapshot 交给 Renderer。配方不兼容时保留旧存档并报错，由应用决定迁移或创建新世界。`restore` 可移除一个压制记录。文件 API 使用有界读取和原子保存；浏览器宿主可以接入 `to_bytes` / `from_bytes`，但这些字节 API 存在本身不代表完整 WASM 场景已通过验收。

可见对象的 `is_current` 检查 Scene、owner、持久实例、作者平移、origin epoch、TerrainSource allocation、当前内容快照和可见帧。每次重新提取、设置或清除 suppression state 后，之前取得的对象立即失效，交互需重新读取当前可见对象。即使相同 URI 和相同 manifest 字节被重新绑定，旧交互结果也不能继续提交。应用仍应在提交前复核自己的玩法条件和存档兼容键，并仅在 `suppress` 返回 `true` 时发放一次性奖励。

## 道路、河流、桥面与洞壁

`myth_terrain::linear_content::LinearContentSource` 保存线性作者对象。每个 `LinearFeature` 有稳定 UUID、kind、控制点、宽度/肩带或河床深度/墙高、可选地表 layer ID 和 material binding slot。控制点使用整数 `base_cell` 加局部米偏移；大地址先做整数相减，再计算局部几何。

当前 profile 使用分段直线和连续 ribbon，转角采用有界 miter。它是可保存、可裁分的基础作者表示，不是完整样条编辑器、道路交通系统或水体模拟。多个特征重叠时按 UUID 规范排序依次烘焙，因而源数组顺序不影响结果。

| kind | 地形烘焙 | 独立运行几何与碰撞 |
| --- | --- | --- |
| Road | 中心宽度按控制点高度整平，肩带线性混合，可写入指定 layer 权重 | 道路 ribbon，洞口按 SOLID cell 裁除；地面碰撞仍由 terrain 提供 |
| River | 按水位减去 `bed_depth_m` 生成河床，肩带连接周围地形，可写权重 | 水面 ribbon，始终不是地面碰撞 provider |
| Bridge | 不修改高度场或权重 | 独立桥面，可在桥上或桥下通行 |
| CaveWall | 不修改高度场或权重 | 从作者点高度向上延伸 `wall_height_m` 的垂直墙面；洞口仍由 COVR 编辑负责 |

```rust,ignore
let composition = bake_linear_content(&author_base, &linear_source)?;
let modified_source = &composition.terrain;
let manifest_path = publish_linear_content(&composition, &output.join("linear-content"))?;
// 先对 modified_source 烘焙草石树，再发布最终 terrain root 引用。
```

从完整作者基础输入重新构建，不能对已经带肩带混合的结果反复施加同一配方。`TerrainEditSnapshot` 保存原始 SampleInput、CookRecipe、所有 ContentSource 和可选 composition；P7 候选构建执行此顺序，并保存可恢复快照。

运行页按 terrain Region 裁分。每个片段保留 `author_id` 和 `source_segment`，共享边界由同一个作者三角形插值得到；Region 不各自重新生成样条或随机端点。页内顶点相对 `origin_base_cell` 和 `origin_height_m`，不会把绝对大地址直接压成 f32。每个页独立摘要和读取，单个作者编辑只改变受影响的几何页及地形依赖；未变页保留相同字节和 URI。

`LinearBakeImpact` 列出实际变化的高度/权重 tile 和生成几何 Region。页引用的 `terrain_digest` 绑定该 Region 的 LOD0 数据与空间尺度，排除纯发布 revision、压缩和 pyramid 深度；source→cooked 过程不会无故改变这份依赖。地形改动后必须重新构建相关 composition。

## 独立碰撞与原点

`TerrainLinearStreamer` 提供独立、预算受限的几何 Region 快照。角色路径应使用覆盖完整扫掠范围的快照创建 `TerrainLinearCollisionSnapshot`，再与基础 terrain collider 通过现有组合查询连接。快照仅将 Bridge、CaveWall 的显式碰撞三角形交给 `TriangleMeshCollider`，不会把 River 水面或 Road 视觉偏移变成额外地板。

在每次移动事务前调用 `validate_scene`。缺少扫掠触及的已声明 Region、超三角预算、source/owner/origin 失效时返回 `Unavailable`，应用保持当前位置。独立几何的高度不会替换 terrain height query：桥上查询应明确使用组合碰撞，不能期待高度场凭空增加第二层。

原点迁移时生成绘制自动以新整数原点重新定位。应用持有的碰撞快照必须重新取得或重新建立有效坐标帧。内容 Renderer 对可见 f64→f32 平移误差超过 1 mm 的情况报错；碰撞适配采用更严格的 0.1 mm 检查。生产世界仍需在适当位置迁移原点，不能把局部精度检查解释为无限远浮点坐标支持。

桥面等作者对象也可接入同一应用状态存储。`state.bind_linear_manifest(instance_id, manifest, limits)` 使用 manifest.version/source_sha256 作为严格兼容键；`linear_object_id(namespace, author_id)` 将一名作者的所有 Region 片段映射到同一个稳定 ObjectId。压制后把 snapshot 交给 `renderer.set_terrain_linear_state`，并通过 `TerrainLinearCollisionSnapshot::with_state` 交给碰撞适配，避免出现桥已经消失却仍有隐藏地板的情况。重启和卸载后恢复同一个应用存档即可继续保持禁用状态。任意线性作者源升级会改变兼容摘要，需要明确迁移；这是可用的静态启用/禁用状态路径，不是完整机关脚本系统。

## 验证入口与边界

```powershell
cargo test -p myth_terrain --test content
cargo test -p myth_terrain --test linear_content
cargo run --example terrain_ecosystem --features terrain -- --headless --output output/terrain-ecosystem
```

基础 CPU 检查覆盖身份确定性、洞口/三角面放置、局部依赖失效、跨 Region 端点、道路/河床实际烘焙、独立桥墙和摘要损坏。应用存档、真实 Range、Renderer/GPU、窗口与制作流程由本轮验证记录分别给出证据，不从实例数量推断草 overdraw 或树木阴影成本。当前不承诺跨平台逐位随机生成、GPU 散布、通用世界分区或生产规模性能。
