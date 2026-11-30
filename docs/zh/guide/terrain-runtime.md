# 地形运行、角色通行与原点迁移

本页说明 P3–P5 的运行接口。设计与文件契约见[地形系统](/zh/architecture/terrain-system)、[文件格式](/zh/architecture/terrain-format)；材质支持范围见[地形材质](/zh/guide/terrain-materials)。

## 创建与绘制

启用 `terrain`。加载 cooked 根文件，在 Scene 中创建 `TerrainInstance`，为根文件里的每个 `material_slot` 绑定受支持的 `PhysicalMaterial`。正式路径由 Renderer 自动提取实例、维护 CPU 请求与 GPU 驻留；应用不需要创建地形 Mesh。

```rust,ignore
let terrain = assets.load_terrain("world/cooked.myth-terrain")?;
let root = assets.terrains.get(terrain).unwrap().root.clone();
let n = i64::from(root.grid.tile_cells);
scene.set_initial_world_origin(WorldOrigin {
    base_cells: [root.base_tile_bounds.min_x * n, root.base_tile_bounds.min_z * n],
    cell_size_m: root.grid.cell_size_m,
    ..Default::default()
})?;
let mut instance = TerrainInstance::new(terrain);
instance.material_bindings.insert("ground".into(), ground_material);
let owner = scene.add_terrain_instance("Ground", instance);
```

`TerrainRenderConfig` 设置 CPU 页、索引、在途解码、几何、纹理、材质及每帧上传预算。默认相机加载源采用屏幕空间误差和距离；`set_terrain_focuses` 可加入角色附近或传送目的地等额外加载源。预热成功后再移动角色，不能把提出请求当作覆盖已经可用。

其中 `runtime` 的 CPU／索引／页／在途上限按实例计费，`max_instances` 同时限制活跃实例和仍在排空的取消任务；多个实例的最坏 CPU 预留需要据此相乘规划。GPU 几何、纹理、材质及材质准备工作区采用 Renderer 总量限制。它们不是整个引擎的统一内存预算。

`max_request_bytes` 与 `read_bytes` 统计成功返回的 Range，断连前的部分传输不计入，不能当作网络流量硬限额。初始显示需要完整最粗覆盖及 MIXED 细化闭包；闭包超过 `max_pages` 等预算时会明确失败。生产世界的容量与冷启动能力需按 P9 的规模矩阵另行验收。

`runtime.material_lod_bias` 默认为 0，可设为 1，让权重在可用时比几何细一级。新增需求只读取 WGHT，不拉取对应精细 HGHT/COVR；`max_material_pages` 和 CPU／在途预算约束这些独立材质页。当前 profile 明确拒绝更大的 bias。`terrain_world` 使用 bias 1 展示这条路径。

读、解码、准备、上传与完整 cut 激活分离。新 cut 未完整准备好时继续显示旧 cut；预算不足或请求失败不会用部分新 cut 覆盖旧 cut。源 allocation/revision、实例、原点和请求 generation 在提交前复核。取消的 worker 完成排空前不会无界启动替代请求；失败按有限退避策略重试，修复来源后也可调用 `retry_terrain()`。

使用 `terrain_stats()` 查看状态、LOD 分布、过渡、在途与退役资源。账本高水位是该子系统负责的资源与工作区计费，不是进程 RSS 或整张显卡的 VRAM。应用还需为普通 Mesh、Gaussian、后处理等预留资源。

移除实例会释放其页和生成的绘制资源；仍由 AssetServer 持有的 TerrainAsset 根描述与已访问索引缓存属于源资产生命周期。实例页数归零不能解释为整个资产服务器的地形元数据也已清空。

正式路径使用同一几何参与颜色、深度、法线与阴影。BasicForward 和 HighFidelity 都使用该路径；GPU-driven `Auto` 会为包含地形的场景使用支持的直接绘制，`Required` 会明确拒绝不支持的组合。`terrain_streaming` 保留为 P2 适配器示例，显式关闭正式路径；新项目参考 `terrain_world`。

## 在独立线程提取地形视图

原生应用可在普通渲染已经建立地形驻留后，由持有 `Renderer` 的线程调用 `publish_ready_terrain()`。返回的 `ReadyTerrainPages` 包含当时可绘制的完整地形页和形变相位，可以通过通道交给拥有场景的线程。一个集合可以供多个视图使用。

```rust,ignore
// 渲染线程完成一次地形更新后，把就绪集合交给场景线程。
let pages = renderer.publish_ready_terrain()?;
ready_sender.send(pages)?;

// 场景线程拥有 extractor、frame、camera 和 assets。
let pages = ready_receiver.recv()?;
let packet = extractor.capture_with_ready_terrain(&frame, &camera, &assets, time, &pages, &[])?;
packet_sender.send(packet)?;
```

提取会按场景中可见的实例选择页，并核对资产库、地形源和放置位置。新建实例、替换源或移动原点后，需要渲染端发布与之匹配的页。渲染线程可以在提取期间继续更新 LOD。回到原渲染器后，用 `begin_snapshot_view` 提交生成的视图包。

就绪集合持有其中所有页，视图包只持有该视图选中的页。应用消费完旧集合后应及时释放它。旧形变相位仍有读者且材质预算已满时，渲染器会继续绘制完整的上一相位。植被和线性附着内容仍通过普通地形流式路径绘制。

## 角色与查询

`TerrainWalkSession` 使用现有 `WalkControls`，按控制器完整一帧扫掠、地面探测、台阶和恢复范围准备 LOD0 碰撞页。它与相机可见页独立；转头或卸载精细视觉页不会撤掉脚下碰撞。

```rust,ignore
let origin = scene.world_origin();
let mut walk = TerrainWalkSession::new(&assets, owner, origin.base_cells, origin.height_m);
match walk.advance(&scene, &mut controls, &additional_colliders, command, dt)? {
    StreamedWalkAdvance::Ready(update) => { /* 提交本帧结果 */ }
    StreamedWalkAdvance::Pending => { /* 保持位置、视角及运动状态 */ }
}
```

损坏、缺失、预算不足或失效的覆盖不会被解释为空地。失败返回 `Unavailable`，控制器不提交部分移动；检查 `walk.collision().stats()`，修复后显式重试。不要在失败时绕过碰撞调用自由飞行来继续原移动。

基础地形遵循固定对角线三角面及 COVR；HOLE 与 OUTSIDE 不生成基础碰撞面。`TriangleMeshCollider` 用于显式注册桥梁、平台、洞壁等独立表面，`CompositeCollision` 选择最早命中并传播任一 provider 的不可用状态。这里实现的是双面三角表面查询，不是将高度场下方全部空间定义为实体体积，也不是刚体系统。

CPU 的 `TerrainQuerySnapshot` 保留不可变页与 revision，可做高度、法线、完整区间射线及有限 AABB 三角查询，质量为 `AuthoritativeLod0`。Renderer 的 `terrain_raycast` 命中当前显示的实际 LOD/过渡几何，质量为 `VisualLod`；可见近似不能替代玩法权威碰撞。异步消费视觉命中前检查 `hit.is_current(scene, assets)`，拒绝旧源或旧原点的结果。

## 原点事务与存档

Scene 的水平原点使用整数 base-cell 地址，位移先做整数相减再转换为局部米坐标。一个 Scene 的地形共享格距。首次创建或加载时设置初始原点；发布第一帧后只能通过迁移接口改变坐标帧。

当前 profile 限制原点地址绝对值不超过 `2^50` 个 base cells，单次局部位移分量不超过 `2^20` 米，且转换到 f32 的误差不超过 0.1 mm。跨越更远距离的传送应重新建立局部场景，并预热目标覆盖。应用事务会检查碰撞 session 的旧原点和格距是否与 Scene 一致；使用 P3 旧式显式坐标帧的应用，需要先建立一致的 Scene 初始原点才能迁移。

```rust,ignore
rebase_terrain_world(
    scene,
    &mut [&mut player_controls],
    &mut [&mut player_terrain_session],
    &mut [&mut independent_platform_frame],
    next_base_cells,
    next_height_m,
)?;
```

在模拟帧之间、发布下一渲染帧之前执行。所有应用持有的角色控制器和独立 collider placement 都要注册到同一事务；直接从 Scene 节点读取变换的 collider 已随节点移动，不能重复注册。事务预先验证全部参与者，再移动普通根节点、相机、灯光、Gaussian 层级和 WorldMarker 的独立 anchor。角色的插值历史、出生点一起移动，速度与朝向保持不变；碰撞快照撤销，渲染时间历史按新 epoch 重建。

地形 owner 保持作者空间变换，运行顶点相对新整数原点放置。当前要求地形 owner 为独立根节点，且只能平移，不能包含普通子节点或复用为 Mesh/Camera/Light。尚无迁移协议的 native behavior、动画 mixer/sequence 和 helper batch 会在修改前明确拒绝事务。不能据此宣称任意应用私有坐标缓存都已自动支持原点迁移。

Scene IO 当前写出 v11。`world_origin` 自 v10 起保存原点和对应的局部节点及标记坐标。缺省该字段的场景（包括 v1–v9）使用零地址和零高度，并从实际引用的 terrain roots 推导共同格距。没有地形时格距为 1 m。多块地形必须使用相同格距，显式 `world_origin` 也必须匹配。捕获和再次保存时会写出已确定的原点，重开后按同一坐标系恢复。运行 epoch 在加载时重新建立。

v11 的 `content_bindings` 记录地形内容原型所使用的逻辑几何和材质。搬迁场景还需携带地形根、容器及各原型的资源来源。带编辑需求的工程应另外保留作者源或恢复快照。 [保存场景](scene-io.md#升级旧场景) · [地形编辑与恢复](terrain-editing.md)

## 可复现示例

```powershell
cargo run --example terrain_world --features terrain -- --headless --output output/terrain-world-hf
cargo run --example terrain_world --features terrain -- --headless --basic --output output/terrain-world-basic
cargo run --example terrain_world --features terrain -- --headless --high-address --output output/terrain-world-high
cargo run --example terrain_world --features terrain -- --output output/terrain-world-native
```

示例保留规范化源、cooked 数据、固定阶段截图和 JSON 统计，覆盖近中远景、四块交点通行、原点迁移与卸载。自动验证结果和画面审阅属于不同证据层；具体通过项、设备和限制以该版本的验证记录为准。
