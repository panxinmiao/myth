# 3D Gaussian Splatting (3DGS) Hybrid Rendering

Myth 将 3D Gaussian Splatting 作为一等渲染域接入传统多边形 PBR 管线。当前版本同时提供分页、编码感知的静态 Gaussian 管线，以及兼容 PlayCanvas / SuperSplat `lod-meta.json` 的 out-of-core Streamed SOG 运行时；两者共享 GPU preprocess 与持久 source-page 驻留。

## 1. Enabling the 3DGS Feature

`3dgs` 开启基础数据、PLY 加载与渲染能力；`3dgs-full` 是包含所有当前 3DGS 格式和 voxel 碰撞能力的便捷入口。对构建体积敏感的应用仍可只启用实际需要的格式：

```toml
myth-engine = {
    git = "...",
    branch = "main",
    features = ["3dgs-full"]
}
```

| 特性 | 用途 |
| --- | --- |
| `3dgs` | Gaussian 场景组件、PLY 加载与渲染管线 |
| `3dgs-full` | 完整 3DGS 支持，包括 NPZ、SPZ、SOG 与 voxel 碰撞 |
| `3dgs-npz` | 压缩 NPZ 点云 |
| `3dgs-spz` | SPZ v4 点云 |
| `3dgs-sog` | PlayCanvas / SuperSplat 静态 SOG v2 与 Streamed SOG |
| `3dgs-voxel` | SplatTransform / PlayCanvas 1.1 压缩 voxel 碰撞伴随资产 |

## 2. 加载与渲染

通过 `AssetServer` 加载资产会立即返回句柄，解析完成后自动进入资产存储：

```rust
let npz_cloud = engine
    .assets
    .load_gaussian_npz("assets/3dgs/point_cloud.npz");
let spz_cloud = engine
    .assets
    .load_gaussian_spz("assets/3dgs/scene.spz");
let sog_cloud = engine
    .assets
    .load_gaussian_sog("assets/3dgs/scene.sog");
let streamed_cloud = engine
    .assets
    .load_gaussian_sog("assets/3dgs/city/lod-meta.json");

let node = scene.add_gaussian_cloud("gaussian_cloud", sog_cloud);
scene.edit_node(node).set_rotation_euler(
    std::f32::consts::FRAC_PI_2,
    0.0,
    0.0,
);
```

如需等待解析完成，可使用异步接口：

```rust
let handle = engine
    .assets
    .load_gaussian_sog_async("assets/3dgs/scene.sog")
    .await?;
```

`3dgs-sog` 接受两种静态 SOG v2 布局和一种流式入口：

- SuperSplat 导出的单文件 `.sog` ZIP；
- 未打包的 `meta.json`，其引用的 lossless WebP/PNG 数据流会相对于元数据文件解析。本地路径与 HTTP/WASM 资产源使用同一入口。
- Streamed SOG 的 `lod-meta.json`；其 `filenames[]` 子资源及各自 WebP/PNG streams 会按相机需求加载。本地也可把包含该文件的目录传给 `gaussian_splatting` 示例的 `MYTH_GAUSSIAN_ASSET`。

对 Streamed SOG，顶层 handle 在 environment 与最粗 LOD bootstrap chunks 完整就绪后变为 loaded；这不代表全场景已下载。异步入口等待的也是这个可渲染 bootstrap 边界，后续细层由 renderer 自动请求。

如果字节已经在内存中，可直接调用低层解码器。所有低层 PLY、NPZ、SPZ 和 SOG 解码器现在都返回分页 `GaussianAsset`：

```rust
use std::io::Cursor;

let asset = myth::load_gaussian_sog(Cursor::new(sog_bytes))?;
let handle = engine.assets.gaussian_assets().add(asset);
```

低层 `load_gaussian_sog` 只解析打包的 `.sog`；未打包布局需要 `AssetServer` 来解析关联数据流。`gaussian_clouds`、`GaussianCloudHandle` 与 `add_gaussian_cloud` 是暂时保留的命名和句柄兼容 API，其句柄背后存储的有效载荷已经是 `GaussianAsset`。原始 `GaussianCloud` 数据需要显式通过 `GaussianAsset::from_legacy` 转换。

::: warning 必须使用高保真管线
3DGS 依赖高精度深度缓冲与后处理合成逻辑。初始化 `App` 时，应显式使用 `RenderPath::HighFidelity`。
:::

## 3. `GaussianAsset` 内存与渲染模型

各格式共享 `GaussianAsset` 的语义和页面接口，但不强求相同的物理内存布局：

| 来源 | 页面编码 | 当前保留方式 |
| --- | --- | --- |
| PLY / SPZ | `MythPackedV1` | 24 B 紧凑几何记录 + 与实际 SH degree 匹配的 f16 外观表 |
| NPZ | `MythPackedV1` | 紧凑几何记录；可在页面间共享带索引的 SH 表 |
| SOG v2 | `SogV2Native` | position 为 f32；scale/quaternion/SH0/label 保持紧凑字流，codebook/palette 跨页面共享 |

SPZ v4 的官方 SH degree 4 文件可以加载，但当前 Myth shader 最高计算 degree 3，因此加载器会发出警告并省略最高的 `l=4` band；其余 degree 0–3 数据保持不变。

默认页面包含最多 65,536 splats。渲染器为每个 encoding 选择对应的 GPU preprocess，在 GPU 上重建 quaternion、scale、covariance 和外观数据。同一视图中累积语义兼容的场景实例会把可用页面 append 到同一个 camera-dependent workset，再进行一次逐点全局排序和一次 indirect draw；页面和实例都不会各自排序。满足设备限制的 fully-active indexed `MythPackedV1` 小资产可把多个 CPU 页面合并成一个物理 GPU 上传/驻留单元，以保留快速路径。

原始展开的 `GaussianCloud`/`LegacyExpanded` 只用于显式的程序化兼容、参考展开和 conformance 工具。`GaussianAsset::expand_for_reference()` 会重新生成完整的约 128 B/splat CPU 结构，成本很高，不应放在正常加载或渲染路径中。

## 4. 点数、工作集与驻留边界

当前没有 SOG 特有的 100 万（native）/50 万（WASM）splat 上限。该旧限制来自已经移除的展开兼容路径，并不是 SOG v2 格式限制。静态 SOG 加载器仍会检查 archive、压缩流、图像尺寸与解码图像总字节数，以避免不受控的资源分配；这些安全预算与点数兼容上限是两回事。

渲染器另有**逐视图 active workset budget**：当前默认 native 400 万、WASM 200 万 splats，并会受设备 storage-buffer 能力进一步约束。它限制一个兼容 workset 在一帧内 preprocess、排序和绘制的总数，不限制资产能够解析的点数。renderer 使用 u64 全局前缀把容量确定、精确地分配到各实例/页面，因此多实例不会各自获得一份完整预算，也不会各自分配整套 projected/sort buffers。

::: info 静态页面驻留与 Streamed SOG 生命周期不同
静态资产的 source pages 会按页面中心到相机的距离近优先请求，但 CPU 完整持有资产且可见页面最终全部请求。Streamed SOG 则先做叶 AABB 视锥裁剪与 camera LOD，只在 CPU cache 中保留受需求和预算控制的完整 chunks；两条路径最终进入同一个预算化 GPU source-page 驻留域。
:::

`RendererSettings::gaussian_residency` 提供两个独立配置：持久 compact GPU source buffer 的 soft budget，以及每提交帧的 source upload byte budget。默认值如下：

| 目标 | GPU source soft budget | 每提交帧 upload budget |
| --- | ---: | ---: |
| Native | 512 MiB | 64 MiB |
| WASM | 192 MiB | 16 MiB |

第一个合法上传单元即使大于逐帧 byte budget 也允许前进，避免大页面永久停滞。经过时间的 TTL 始终会回收过期单元；另外，超过 soft high watermark 后，确定性 LRU 会向 75% low watermark 驱逐本次提交未使用的驻留单元。当前 submitted working set 不会为满足 soft budget 而被丢弃，因此可能暂时处于 over-budget 状态。共享 SH table、SOG codebook/palette 的物理 buffer 只计算一次 source bytes。

驻留变更是提交事务：source replacement、upload、last-used age、eviction 和统计只在 queue submission 成功后发布，放弃的 graph attempt 或失败的 surface acquisition 不会污染持久状态。`Renderer::gaussian_residency_stats()` 可读取最近一次成功提交的 resident/requested/miss/uploaded/deferred/evicted residency units 与 source bytes。一个单元通常对应一个 CPU 页面；fully-active indexed `MythPackedV1` 会把多个 CPU 页面合并为一个单元。resident/evicted bytes 是物理 buffer 去重后的精确值，request/miss/upload/deferred bytes 是预算计费估算；这些统计不包含输入 archive、解码峰值、allocator slack 或 transient active workset。

Gaussian scene instance 的 handle、visibility 和 world matrix 由 `PersistentRenderWorld` 根据 Scene mutation 增量维护，并随 dormant scene domain 保留。因此没有 mutation 的静态暖帧不再扫描 `scene.gaussian_clouds`；Scene 仍是唯一权威，RenderWorld 不持有 Gaussian 资产内容或版本。

## 5. SOG v2 兼容边界

当前静态 SOG v2 加载器验证元数据版本、流尺寸、调色板与索引范围，解码 means，并让 rotation、scale、opacity、SH 和 antialias 设置进入紧凑的 `SogV2Native` 资产。自包含 `.sog` 必须实际包含所有引用流；未打包 metadata 只接受安全相对路径，不跟随绝对 URL 或 bundle 缺失项的外部回退。

官方 **Streamed SOG** 并不是“把静态 SOG 全部下载后再加载”。当前实现解析正式 v1 与 SuperSplat 预发布 `lod-meta.json`，获取完整 SOG chunk 子资源，并把清单中的 `offset/count` 解释为解码后的 splat-index 区间，而非 HTTP byte range。一个 chunk 只产生一组物理页面；其所有叶/LOD 区间共享这些页面和 codebook/palette。

请求器全局最多并发两个 chunk job，失败最多重试两次，支持逻辑取消、迟到结果代际丢弃和冷却后的 LRU 淘汰。CPU cache 默认 native 512 MiB、WASM 128 MiB。`GaussianStreamSnapshot::stats()` 同时提供 accepted-generation 的完整 fetch/decode 次数、编码/紧凑字节、wall time、失败与逻辑取消统计；迟到或已取消 completion 不计入工作量。相机选择使用视锥、最近 AABB 距离、FOV 修正、稀疏 LOD 与 scene-wide splat budget；切换保持同叶旧层，直到新层的所有 GPU pages 已成功提交。内部树节点没有 splat，因此回退使用同一叶节点的更粗层，而不是父节点。

可通过 `RendererSettings::gaussian_streaming` 调整 `lod_base_distance`、`lod_multiplier`、`behind_penalty` 和 `scene_splat_budget`。默认距离阈值为 5、层级倍率为 3、behind penalty 为 1；`scene_splat_budget = 0` 表示不做额外的逻辑 LOD budget 调整，逐实例 active workset 与 GPU residency budgets 仍然生效。

## 6. 混合渲染管线

Myth 的 3DGS 管线与 PBR 帧合成共享深度和色彩约定：

1. **深度遮挡：** Gaussian 光栅化读取不透明几何阶段产生的深度缓冲，使传统模型与 Gaussian 场景正确互相遮挡。
2. **色彩空间：** 线性资产直接在线性空间累积；sRGB 资产先按标准 3DGS 的源空间累积，再在合成时去预乘、转换为线性并重新预乘，之后统一进入 Bloom 和 Tone Mapping。相同 `color_space` 的 Gaussian 实例共享一个全局排序 workset；若混用，运行时会拆分兼容 workset、发出警告，并继续采用最近 workset 的合成设置。跨不同色彩空间 workset 的透明度顺序仍是兼容性降级，因此生产资产应统一设置或拆分合成域。sRGB 路径会应用资产的 `opacity_compensation` 指数。

## 7. Walk 碰撞与控制器

`3dgs-voxel` 可通过 `AssetServer::load_voxel_collision` 加载官方 1.1 `scene.voxel.json` 与同 stem 的 `scene.voxel.bin`，也可直接加载包含唯一同 stem 配对文件的发行版 `scene.voxel.zip`。运行时拒绝不安全路径、多余文件和不匹配配对，严格校验 metadata、精确 binary 长度、24-bit 索引和 breadth-first sparse voxel octree，并原样保留压缩 node/bitmask；不会把它展开成密集 voxel grid。Native 本地 JSON/BIN 与 ZIP source-loader 都把受限 chunk 直接写入最终 `u32` node/leaf storage，不同时常驻完整 `.voxel.bin` staging buffer；HTTP/WASM archive 则先受总字节上限保护。公开的借用式 `decode_voxel_collision` 和流式 archive `decode_voxel_collision_archive` 分别供已持有配对 bytes 或 ZIP reader 的调用方使用。`CollisionQuery` 提供 occupancy、raycast 与兼容 penetration；`CharacterCollisionQuery` 为 controller 提供 `Ok(None)=clean` 的无歧义 capsule overlap，以及带 fraction、distance 和 normal 的连续 capsule cast。查询使用固定 64 层栈直接遍历 SVO。Myth 面向角色的查询把 `gridBounds` 外视为 solid，这是防止角色逃出有限碰撞域的安全策略，也是与当前 SuperSplat 的有意差异：SuperSplat 普通碰撞把越界视为空，只在 spawn 检查中拒绝越界候选。点击导航使用单独的 `raycast_occupied`，只命中实际 occupied voxel，不会把有限网格边界误当成场景表面。

voxel 1.1 的 bounds 已处于 PlayCanvas render frame，而 Myth 的 Gaussian shader 使用自己的 render-local frame。不要直接把两者当成同一坐标系；用 `playcanvas_voxel_to_gaussian_render_local_transform()` 把 voxel local 接到 Gaussian node transform：

```rust
let voxel_handle = engine
    .assets
    .load_voxel_collision_async("assets/3dgs/scene.voxel.json")
    .await?;
let voxel_asset = engine
    .assets
    .voxel_collisions
    .get(voxel_handle)
    .expect("voxel handle 已完成异步加载");

// gaussian_node_to_world 为同一 Gaussian scene node 的 Affine3A world transform。
let voxel_to_world = gaussian_node_to_world
    * playcanvas_voxel_to_gaussian_render_local_transform();
let world_query = TransformedCollision::new(voxel_asset.as_ref(), voxel_to_world)?;

let eye = Vec3::new(0.0, 1.6, 0.0);
let mut walk = WalkControls::new(eye, eye + Vec3::NEG_Z);
walk.spawn_near_voxel(&world_query, eye, VoxelWalkSpawnPolicy::default())?;

// 每帧：look_enabled 只应在后端确认 cursor capture 后为 true。
walk.update(camera_transform, &engine.input, &world_query, look_enabled, dt)?;
```

这个 adapter 等价于绕 Y 轴 180°：PlayCanvas voxel 1.1 相对源 PLY 绕 Z 轴 180°，Myth Gaussian render-local 相对源 PLY 绕 X 轴 180°。`TransformedCollision` 当前只接受 uniform scale、无 shear 且保持 local Y 与 world Y 平行的 node transform，以保证 sphere/竖直 capsule 语义不被悄悄扭曲。

`WalkControls` 使用参数化 profile，默认 60 Hz 固定物理步并限制每帧最多追赶 10 步。它实现 bounded multi-contact recovery、连续 sweep-and-slide、显式低台阶事务、ground snap、重力、Space 跳跃以及 `Grounded / Airborne / Stuck` 状态。每个 fixed tick 只提交最终通过 overlap 检查的 clean pose；某个 tentative contact 无法局部恢复时，移动会回滚到 last-known-clean 并视为 blocked，而不是污染持久状态。相机继续在 fixed poses 之间插值，因此碰撞修复不会引入显示帧级跳变。`spawn_near_voxel` 在有限半径内按 voxel lattice 由近及远搜索，要求完整脚印有真实 occupied floor、地面高差可接受、最终 inflated capsule 有净空，并由 `max_search_samples` 硬限制同步工作量；失败不会修改当前状态或覆盖旧 spawn。成功的 pose 会成为 `reset_to_spawn` 的事务恢复点。默认桌面映射为 WASD、Shift 2×、Ctrl 0.5×；relative mouse 只在调用方确认 cursor capture 后生效。Myth 的名义 capsule 半径为 0.2 m、总高 1.7 m、eye height 为 1.5 m；0.015 m skin 只扩大查询形状。角色尺寸、eye height、step 与速度都不是文件格式常量，必须保持可配置。

`Camera::screen_ray` 提供平台无关、基于物理像素的未抖动 world ray；`WalkTargetNavigator` 把一个 world-space 目标转换成与键盘相同的 `WalkCommand`，所以 Point-and-Go 不会绕过 capsule collision、重力、台阶或 fixed-step 事务。当前 navigator 是直线 steering 而非 navmesh/pathfinding：目标被障碍挡住时会结束为 `Blocked`，controller 仍停留在 Walk。

当前实现吸收 SuperSplat 的交互约定，但没有把不同物理模型伪装成逐项等价。对照基于 [SuperSplat viewer v1.22.4 Walk controller](https://github.com/playcanvas/supersplat-viewer/blob/main/src/cameras/walk-controller.ts)：

| 行为 | SuperSplat | Myth 当前实现 |
| --- | --- | --- |
| 碰撞/贴地 | 离散移动后 overlap、五条射线、0.2 m hover 与弹簧 | 连续 capsule CCD、显式 step 与 ground snap |
| 默认相机高度 | 1.3 m eye offset + 0.2 m hover，实际约 1.5 m | 1.5 m eye height，无 hover |
| 默认移动 | 4 m/s，ground/air gain 7/1 | 2 m/s，ground/air gain 7/1，可配置 |
| Walk FOV | 90° | 示例进入 Walk 时 90°，退出后恢复 Orbit FOV |
| 点击移动 | voxel collision ray + 直线 steering | 相同；使用通用 `Camera::screen_ray` 与 occupied-only voxel ray |
| spawn | 5 m voxel-lattice 搜索并检查脚印支撑/净高 | 默认 5 m voxel-lattice 搜索；增加完整 capsule/bounds 检查和显式工作预算，失败保留 Orbit |
| 越界 | 普通碰撞为空，spawn 拒绝 | 角色查询为 solid |

`gaussian_splatting_viewer` 是人工查看 Gaussian 与 Walk 的统一示例。它把 Gaussian 与可选 voxel collision 作为两个独立资产，不根据文件名隐式猜测 sidecar。Native 启动方式：

```powershell
cargo run --release --example gaussian_splatting_viewer --features 3dgs-full
```

在界面中先打开或拖入 Gaussian，再通过独立按钮选择可选的 `.voxel.json` 或 `.voxel.zip`；JSON 形式要求 sibling `.voxel.bin` 可由相同路径解析，ZIP 是适合单文件选择与分发的自包含形式。切换 Gaussian 会退出 Walk 并清除旧 sidecar，避免碰撞数据与画面错配；也可以显式移除 collision。

collision ready 后，点击 `Choose Walk spawn on surface`，再在画面中点击 occupied surface 选择出生点；Viewer 会从命中地面加 eye height 后执行有界近邻搜索。Tab 也会尝试从当前 Orbit 相机附近快速进入，失败仍保留 Orbit。进入 Walk 后默认是 `Point-and-Go`：左键点击 occupied collision surface 设置目标，点击时按 Shift/Ctrl 分别使用 2×/0.5× 速度。WASD/Space 会立即取消自动目标并使用同一套碰撞控制器手动移动，但不会隐式锁定指针；右键只有在 cursor lock 成功后才切换到 `Direct`。Escape 释放并回到 Point-and-Go，R 回到最后一次成功 spawn，Tab 返回 Orbit。当前 winit 接线只在 Native 后端将同步成功视为已捕获；Web 的 `requestPointerLock()` 返回并不代表浏览器已经锁定，而异步 `pointerlockchange/error` 生命周期尚未接通，因此 Web 继续显式报告不支持，不会伪报 capture。

`gaussian_splatting` 保持为无 egui 的渲染/性能基准。它只在 `MYTH_GAUSSIAN_PROBE=1` 的无窗口开发门禁中读取显式 `MYTH_GAUSSIAN_VOXEL` 和可选 `MYTH_GAUSSIAN_WALK_SEED`；seed 是 **world-space eye position**，属于 scene/application policy，voxel 1.1 metadata 不保存 SplatTransform 生成时的 seed：

```powershell
$env:MYTH_GAUSSIAN_PROBE = '1'
$env:MYTH_GAUSSIAN_ASSET = 'E:\3dgs\[See the World] Castello di Buttrio.sog'
$env:MYTH_GAUSSIAN_VOXEL = 'E:\3dgs\[See the World] Castello di Buttrio.voxel.zip'
$env:MYTH_GAUSSIAN_WALK_SEED = '0.075,1.45,2.475'
cargo run --release --example gaussian_splatting --features '3dgs-npz,3dgs-sog,3dgs-voxel'
```

真实门禁使用 [Castello di Buttrio](https://superspl.at/scene/e28eaeaf)（CC BY 4.0）：8,119,332 splats、voxel 1.1、5 cm resolution、1,244,911 node words 和 1,350,220 leaf words。SOG SHA-256 为 `E61270AB3855F55751D13D03F491E83169D649DDDA794C82CF463003409E0E2B`，voxel ZIP SHA-256 为 `E49543C62B7DE065B3527988B83FCE3551FE9FC921F6D6F097AEF34F26B3C31F`。其 10,380,524-byte binary 的最终 tree 为 9.900 MiB；Native 本地 JSON/BIN 或 ZIP reader 都只在最终 tree 之外保留 64 KiB I/O scratch（ZIP 目录等小型解析数据除外），不再额外常驻完整 binary。无窗口 gate 会在所有 Gaussian load/trace/readback 计时结束后单独加载 sidecar，以小半径验证 seed、坐标 adapter，并执行 1,800 fixed ticks 的多方向/转向/跳跃路径；每一步都断言 capsule clean，并要求显著位移与真实 jump。它还从已走通的轨迹采样可达目标，要求 Point-and-Go 以 `Arrived` 完成，之后再验证 reset。它不会污染 Gaussian 性能样本，也不会启动 GUI。

当前剩余工作是独立的 Web 输入切片（真实浏览器 sidecar URL、`pointerlockchange/error`、tap/mobile input）以及接近 24-bit 极限 sidecar 的浏览器内存门禁。Native Point-and-Go 当前只以 voxel collision 为目标；若未来需要在缺少 sidecar 或碰撞与视觉细节不一致时仍精确选中 Gaussian，需要再接入统一 scene-picking/Gaussian picker，而不是改变 controller。Native/HTTP source-loader 的完整 binary 双驻留已经消除；查询热路径和 `VoxelCollisionAsset` 的两个紧凑 `Box<[u32]>` 布局保持不变。

## 8. 可重复性能与流式 trace

`gaussian_splatting` 默认仍是无 egui 的窗口示例。Native 下显式设置 `MYTH_GAUSSIAN_PROBE=1` 后，同一个 binary 会改走 1280×720 headless 路径，使用真实加载器、场景提取、RDG、GPU preprocess/sort/render 与最终 readback；所有等待阶段都有 deadline，完成后正常返回，不发送窗口消息或调用 `process::exit`。`0/false/no/off` 都表示关闭探针。

```powershell
$env:MYTH_GAUSSIAN_PROBE = '1'
$env:MYTH_GAUSSIAN_ASSET = 'E:\3dgs\Apartment Pool'
$env:MYTH_GAUSSIAN_PROBE_WARMUP_FRAMES = '120'
$env:MYTH_GAUSSIAN_PROBE_TRACE_FRAMES = '600'
$env:MYTH_GAUSSIAN_PROBE_TIMEOUT_SECS = '120'
$env:MYTH_GAUSSIAN_PROBE_INSTANCES = '1'
$env:MYTH_GAUSSIAN_PROBE_GPU_SYNC_FRAMES = '4'
cargo run --release --example gaussian_splatting --features '3dgs-npz,3dgs-spz,3dgs-sog,rdg_bench_support'
Remove-Item Env:MYTH_GAUSSIAN_PROBE
```

Streamed SOG 的 cold camera trace 以 60 Hz pacing 驱动，给网络/解码/LOD 生命周期真实的推进时间；warm trace 从同一个 far-camera 样本重新开始并使用已缓存数据。静态资产两阶段不 pacing。settle 阶段会等待 fetch/decode 空闲，并要求 stream/residency 快照连续若干个提交帧不再变化；因此，因常驻预算而永久 deferred 的页面不会被误判成超时。默认每 4 帧做一次同步 headless readback，把 in-flight GPU 工作限制在接近正常 swapchain 的窗口内；这个同步点计入 phase wall/CPU-active time，避免 CPU submit loop 超前后制造 OOM 或虚高 FPS。`MYTH_GAUSSIAN_PROBE_GPU_SYNC_FRAMES=0` 只适合帧数已严格受限、并且明确只比较 CPU submission 的诊断，不应用于正式 GPU 回归结论。

输出分别报告 coarse-ready/settle、CPU-active p50/p95/p99、异步 RDG GPU timing、**本 phase 增量**的请求重试/取消与 fetch/decode 字节/时间、CPU/GPU source residency 峰值；最终还会把可见 Gaussian 帧与隐藏所有 cloud 后的背景帧做 readback 差分，若 Gaussian 没有贡献任何像素则失败。`MYTH_GAUSSIAN_PROBE_INSTANCES` 可用于 2/8/32 实例的全局 workset 压力验证，但单实例基线与多实例扩展必须分别比较；不同 probe 版本或不同 sync interval 的数值不能直接当作同一 A/B 样本。

## 下一步

- 了解静态导入、流式资产和运行时之间的边界 → [Gaussian Runtime 架构与路线](/zh/architecture/gaussian-runtime)
- 理解 3DGS 在帧中的插入位置 → [渲染路径与帧合成](/zh/architecture/rendering-pipeline)
- 在线体验 3DGS Demo → [Gallery](https://panxinmiao.github.io/myth)
