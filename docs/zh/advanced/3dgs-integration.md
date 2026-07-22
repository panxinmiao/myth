# 3D Gaussian Splatting (3DGS) 融合渲染

Myth 将 3D Gaussian Splatting 作为一等渲染域接入传统多边形 PBR 管线。当前版本支持分页静态资产、PlayCanvas / SuperSplat Streamed SOG、GPU source residency，以及可选的 voxel Walk companion。

## 1. 开启 3DGS

`3dgs` 开启基础数据、PLY 加载和渲染能力。大多数应用可以直接使用包含全部格式与 voxel 碰撞的 `3dgs-full`：

```toml
myth-engine = {
    git = "...",
    branch = "main",
    features = ["3dgs-full"]
}
```

对构建体积敏感的应用可以只启用需要的格式：

| Feature | 用途 |
| --- | --- |
| `3dgs` | Gaussian 场景组件、PLY 加载与渲染管线 |
| `3dgs-full` | NPZ、SPZ、SOG 和 voxel 碰撞的完整支持 |
| `3dgs-npz` | NPZ Gaussian 资产 |
| `3dgs-spz` | SPZ v4 Gaussian 资产 |
| `3dgs-sog` | 静态 SOG v2 与 Streamed SOG |
| `3dgs-voxel` | PlayCanvas/SplatTransform voxel 1.1 companion |

## 2. 支持格式与加载

| 入口 | Feature | 加载行为 |
| --- | --- | --- |
| `.ply` | `3dgs` | 静态、分页 `GaussianAsset` |
| `.npz` | `3dgs-npz` | 静态、分页 `GaussianAsset` |
| `.spz` | `3dgs-spz` | 静态、分页 `GaussianAsset` |
| `.sog` | `3dgs-sog` | 自包含静态 SOG v2 |
| `meta.json` | `3dgs-sog` | 未打包静态 SOG v2；关联 WebP/PNG 相对解析 |
| `lod-meta.json` | `3dgs-sog` | 按相机需求加载的 Streamed SOG |
| `.voxel.json` + `.voxel.bin` | `3dgs-voxel` | voxel 1.1 碰撞 companion |
| `.voxel.zip` | `3dgs-voxel` | 自包含 voxel 1.1 companion |

通过 `AssetServer` 加载会立即返回句柄，解析完成后自动进入资产存储：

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

需要等待可用状态时，可以使用异步入口：

```rust
let handle = engine
    .assets
    .load_gaussian_sog_async("assets/3dgs/scene.sog")
    .await?;
```

对于 Streamed SOG，loaded 表示 environment 与最粗可绘制 bootstrap 已就绪，而不是全场景已经下载。更细 LOD 会由 renderer 继续请求。

如果字节已经在内存中，可以直接调用低层 decoder：

```rust
use std::io::Cursor;

let asset = myth::load_gaussian_sog(Cursor::new(sog_bytes))?;
let handle = engine.assets.gaussian_assets().add(asset);
```

低层 `load_gaussian_sog` 只解析自包含 `.sog`；未打包 SOG 需要 `AssetServer` 解析关联资源。已有的原始 `GaussianCloud` 数据必须显式通过 `GaussianAsset::from_legacy` 转换。

::: warning 使用 HighFidelity 渲染路径
3DGS 依赖高精度深度和正确的后处理合成。初始化 `App` 时应使用 `RenderPath::HighFidelity`。
:::

## 3. 内存与渲染模型

所有格式共享 `GaussianAsset` 的语义和分页接口，但不强求相同的物理内存布局：

- PLY、NPZ 和 SPZ 使用紧凑的 `MythPackedV1`。
- SOG 保留适合其量化数据、codebook 和 SH palette 的 `SogV2Native`。
- `LegacyExpanded` 仅用于显式兼容与参考工具。

正常加载路径不会先展开成完整 `GaussianCloud`。`GaussianAsset::expand_for_reference()` 会创建高成本的 CPU 展开数据，不应在正常加载或每帧路径中使用。

renderer 在 GPU 上完成 covariance 和外观准备。同一视图中语义兼容的实例共享逐视图工作集、一次全局深度排序和一次 indirect draw。Gaussian pass 使用不透明几何的深度缓冲，并在 Bloom 和 Tone Mapping 之前合成。

资产用 `GaussianAppearanceEncoding::{Gamma22, Linear}` 描述其拟合颜色的编码方式；这与视图选择的混合域是两个独立概念。`RendererSettings::gaussian_compositing_domain` 提供两种模式：

- 默认的 `ReferenceEncoded` 在 gamma-2.2 域完成 Gaussian 层内混合，再把整个层解析为 linear premultiplied HDR。这与经典 3DGS 直接使用 JPEG/PNG 数值训练的外观更一致。
- `LinearLight` 在 preprocess 中逐 splat 转为 scene-linear 后混合，适合 HDR、雾、Relighting 和强调物理一致性的场景。

无论选择哪种模式，所有可见资产都会先转换到同一个视图混合域，因此仍共享一个工作集、一次点级全局排序和一次 indirect draw。

SPZ v4 可以声明 SH degree 4，但当前 Myth shader 最高计算 degree 3。加载器会发出警告并省略 `l=4` band，degree 0–3 数据保持不变。

未声明具体坐标系的 SPZ 默认按官方约定解释为 RUB。如果明确知道文件来自输出无坐标 tag、但保留原始 RDF 数值的 SplatTransform 工作流，可以显式选择兼容策略：

```rust
let options = myth::SpzLoadOptions {
    untagged_source_frame: myth::SpzUntaggedSourceFrame::SplatTransformRawRdf,
};
let cloud = engine
    .assets
    .load_gaussian_spz_with_options("assets/3dgs/raw-rdf.spz", options);
```

这个选项不会自动检测坐标系。文件中的有效 Adobe 坐标系扩展始终优先；矛盾或损坏的扩展元数据会导致加载失败。

## 4. 点数与资源预算

Myth 没有 SOG 特有的 100 万或 50 万 splat 上限。加载点数与单帧工作集是不同边界：大型资产可以成功解析或流式加载，而 renderer 只会在设备和应用预算内选择当前帧的 splats。

静态 SOG 仍有防止恶意或异常输入导致无界分配的 byte safety limits：

- 单个编码流：64 MiB；
- 所有编码流合计：128 MiB；
- 解码图像合计：256 MiB；
- 自包含 archive：Native 256 MiB，WASM 128 MiB。

默认运行时预算如下：

| 目标 | 逐视图 active splats | GPU source soft budget | 每提交帧 upload budget | Streamed SOG CPU cache |
| --- | ---: | ---: | ---: | ---: |
| Native | 4,000,000 | 512 MiB | 64 MiB | 512 MiB |
| WASM | 2,000,000 | 192 MiB | 16 MiB | 128 MiB |

这些 GPU/CPU cache 值是运行时 soft budget；当前可见工作集或 bootstrap 数据在保证前进时可能暂时超过它们。最终逐视图容量始终与设备 storage-buffer 和 compute limits 相交。

公开配置入口：

- `RendererSettings::gaussian_workset`：逐视图 splat 上限。
- `RendererSettings::gaussian_residency`：持久 GPU source budget 与逐帧上传预算。
- `RendererSettings::gaussian_streaming`：Streamed SOG 距离阈值、LOD 倍率和场景 splat budget。
- `AssetServer::set_gaussian_stream_policy()`：Streamed SOG CPU cache 与全局请求并发；并发有效范围为 1–32，默认 2。

公开统计入口：

- `Renderer::gaussian_workset_stats()`；
- `Renderer::gaussian_residency_stats()`；
- `AssetServer::gaussian_stream_snapshot(handle)?.stats()`。

统计中的 source bytes 不包括输入 archive、图像解码峰值、allocator slack 或逐视图 transient workset。

应用可以用一个入口同时切换这些 Gaussian 预算：

```rust
engine.apply_gaussian_runtime_preset(GaussianRuntimePreset::Performance);
```

`Performance`、`Balanced` 和 `Quality` 是平台感知的起点；它们只重置 Gaussian 相关策略，不修改其他 renderer 设置。需要精细控制时，仍可在应用 preset 后覆盖上述低层配置。

## 5. Streamed SOG

`lod-meta.json` 是真正的 out-of-core 入口，而不是“递归下载全部静态 SOG”。Myth 支持正式 v1 manifest，并兼容当前 SuperSplat 预发布 manifest。

运行时行为：

1. 加载 environment 与各叶节点的最粗表示，使顶层 handle 达到可绘制状态。
2. 根据视锥、距离、FOV 和场景预算选择叶 LOD。
3. 在并发和 CPU cache budget 内获取完整 SOG chunks。
4. 新 LOD 的 GPU pages 完整驻留前继续绘制同一叶的旧层级。
5. 删除或替换顶层 handle 时取消并清理对应流式状态。

manifest 中的 `offset/count` 是 chunk 解码后的 splat-index 区间，不是 HTTP byte range。多个叶/LOD 区间可以共享同一个物理 chunk、页面和外观表。

静态 PLY/NPZ/SPZ/SOG 的 CPU 数据会完整驻留；只有 Streamed SOG 具有上述 out-of-core 生命周期。

## 6. Voxel 与 Walk

`3dgs-voxel` 支持官方 voxel 1.1 JSON/BIN 配对文件和只包含唯一同 stem 配对的 `.voxel.zip`。voxel 是独立的碰撞资产，不会根据 Gaussian 文件名隐式加载。

voxel 1.1 位于 PlayCanvas render frame。将它连接到 Gaussian node 时必须应用坐标 adapter：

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

let voxel_to_world = gaussian_node_to_world
    * playcanvas_voxel_to_gaussian_render_local_transform();
let world_query = TransformedCollision::new(voxel_asset.as_ref(), voxel_to_world)?;

let eye = Vec3::new(0.0, 1.6, 0.0);
let mut walk = WalkControls::new(eye, eye + Vec3::NEG_Z);
walk.spawn_near_voxel(&world_query, eye, VoxelWalkSpawnPolicy::default())?;

// look_enabled 只应在窗口后端确认 cursor capture 后为 true。
walk.update(camera_transform, &engine.input, &world_query, look_enabled, dt)?;
```

`TransformedCollision` 当前要求 uniform scale、无 shear，并保持 local Y 与 world Y 平行。角色尺寸、eye height、step、skin 和速度均是应用配置，不属于 voxel 文件格式。

`Camera::screen_ray` 可生成平台无关的 world ray；`WalkTargetNavigator` 将点击目标转换为与键盘相同的 `WalkCommand`。Point-and-Go 使用直线 steering，不包含 navmesh/pathfinding；目标被障碍阻挡时会以 `Blocked` 结束，但仍保持 Walk 模式。

## 7. Viewer 与交互

统一示例可以加载 Gaussian 和可选 voxel companion：

```powershell
cargo run --release --example gaussian_splatting_viewer --features 3dgs-full
```

先打开或拖入 Gaussian，再通过独立按钮选择 `.voxel.json` 或 `.voxel.zip`。JSON 入口要求同路径下存在 sibling `.voxel.bin`。切换 Gaussian 会退出 Walk 并清除旧碰撞资产，避免画面和 collision 错配。

collision ready 后：

- `Choose Walk spawn on surface` 后点击 occupied surface 选择出生点；
- `Tab` 从当前 Orbit 位置尝试进入 Walk，或返回 Orbit；
- 左键/单指点击设置 Point-and-Go 目标；
- `WASD`/`Space` 切换为手动移动并取消自动目标；
- 按住右键进入 Direct pointer capture，松开后返回 Point-and-Go；
- `R` 返回最后一次成功 spawn；
- `Escape` 可作为兜底释放 pointer capture。

### 场景射线查询

`Scene::raycast` 对 CPU 可访问的静态 triangle mesh 提供场景权威查询：

```rust
let outcome = scene.raycast(
    world_ray,
    &engine.assets,
    SceneRaycastOptions::default(),
);
if let Some(hit) = outcome.hit {
    println!("hit {:?} at {:?}", hit.node, hit.world_position);
}
```

查询使用 Scene 缓存的 world transform；编辑 transform 后应先调用 `scene.update_matrix_world()`。结果会同时返回 `limitations`。skinned、morphed、非 triangle topology 或缺少 CPU 数据的 geometry 不会被静默当作精确 miss；可通过 `allow_bounds` 明确允许 bounds fallback。这个 CPU 查询不覆盖 Gaussian，画面中的 Gaussian 应使用下面的异步拾取。

### 异步画面拾取

启用 `3dgs` 后，可以对后续某个提交画面发起非阻塞拾取。请求按 FIFO 处理，每个合格 view 最多推进一个请求：

```rust,ignore
let request = engine.request_visual_pick(
    myth::math::UVec2::new(pixel_x, pixel_y),
    VisualPickOptions::default(),
)?;

match engine.try_resolve_visual_pick(request)? {
    VisualPickStatus::Pending => {}
    VisualPickStatus::Ready(result) => {
        if let Some(hit) = result.hit {
            println!("hit {:?} at {:?}", hit.node, hit.world_position);
        }
    }
    _ => {}
}
```

坐标使用渲染目标的物理像素，原点在左上角；Web UI 需要先按 canvas 的实际 backing-size 将 CSS 坐标换算为物理像素。结果描述已提交画面中的可见位置，不代表该位置可行走；Walk 仍使用 voxel collision。当前 coverage 包含 `VisualPickCoverage::GAUSSIAN`，但不包含 opaque mesh；默认 alpha threshold 为 `0.3`，因此 `hit: None` 既不排除同一像素上的 opaque mesh，也不排除低于阈值但仍可见的 Gaussian。调用方应持续轮询结果，或在放弃请求时调用 `cancel_visual_pick`。

## 8. Web 资产与部署

Web Viewer 可以通过 URL fragment 指定画面与碰撞资产：

```text
#content=<Gaussian 或 lod-meta.json URL>&voxel=<voxel URL>&spz-frame=splat-transform-raw-rdf
```

参数值需要正常 URL 编码。fragment 不会进入托管服务器的 request target 或 Referer，因此应优先用于携带 signed asset URL。旧的 query 入口只适合不带自身 query/fragment 的公开资产。

`spz-frame` 只影响没有具体坐标 tag 的 SPZ，可选值为 `official-rub`（默认）或 `splat-transform-raw-rdf`；Viewer 不会根据数据内容猜测。

部署限制：

- 资产 URL 必须是 HTTP(S)，且不能在 userinfo 中包含 username/password。
- HTTPS 页面拒绝加载 HTTP 资产。
- 浏览器无法在 redirect 前检查目标，因此 Myth 的 HTTPS Fetch 会拒绝所有 redirect；请提供最终直达 HTTPS URL。
- 每个 HTTP 请求具有 30 秒 deadline。发布页面建议发送 `Referrer-Policy: no-referrer`。
- Myth 自有日志会移除 URL userinfo、query 和 fragment。不要在使用 signed URL 时全局启用 `ureq=trace`，第三方 transport 日志可能在 Myth 脱敏前输出完整 URL。
- `AssetReadCancellation` 是单次读取范围的取消 token，不等同于取消可能被多位调用者共享的 `AssetServer` handle。
- 当前 WASM HTTP backend 面向浏览器主线程；Node.js 和 WebWorker 不是当前支持目标。

## 9. 当前限制

- 静态 Gaussian 资产不是 out-of-core；大型静态资产仍会完整占用 CPU source memory。
- `ReferenceEncoded` 保证 Gaussian 层内的训练编码域混合；它在 Bloom/Tone Mapping 前解析为 linear premultiplied 层，不等同于在任意 HDR 背景上执行最终 display-referred gamma 混合。
- SPZ degree 4 的最高 SH band 暂不渲染。
- Point-and-Go 不执行寻路。
- relighting 尚未包含在当前公共运行时中；画面拾取目前只覆盖 Gaussian，不返回 opaque mesh hit。

## 相关文档

- 理解资产、驻留与流式边界 → [Gaussian Runtime 架构](/zh/architecture/gaussian-runtime)
- 理解 3DGS 在帧中的插入位置 → [渲染路径与帧合成](/zh/architecture/rendering-pipeline)
- 在线体验 3DGS Demo → [Gallery](https://panxinmiao.github.io/myth)
