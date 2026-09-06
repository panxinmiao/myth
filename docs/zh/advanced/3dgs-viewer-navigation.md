# Gaussian Viewer 与导航

`gaussian_splatting_viewer` 示例是 Myth 用于检查常驻资产、MGS、Streamed SOG 兼容场景、Gaussian Package、resident voxel collision 与实验性 streamed MCS companion 的通用界面。它也展示了应用可以独立复用的相机与拾取 API。

## 运行 Viewer

```powershell
cargo run --release --example gaussian_splatting_viewer --features 3dgs-full
```

Native 版本可以打开或拖入 PLY、NPZ、SPZ、SOG、MGS、loose MGS manifest 或 Gaussian Package。Loose manifest 可以从文件系统解析 sibling resource。需要碰撞时，再单独选择 `.voxel.json` 或 `.voxel.zip`；JSON 入口要求存在同 stem 的 `.voxel.bin` sibling。

Web Viewer 可以通过浏览器 picker 打开常驻文件，但 MGS 和 Loose Package 应通过 HTTP 托管并使用 URL 启动：

```text
#content=<URL 编码后的 Gaussian 或 Package URL>&voxel=<URL 编码后的 voxel URL>
```

浏览器选中的 loose manifest 无权读取任意 sibling，浏览器直接选择的 packed `.mgs` 也无法使用 Viewer 的有界 Range transport。通过 HTTP 托管可让生命周期更明确，并使流式行为接近真实部署。

切换 Gaussian source 会清除属于上一场景的碰撞数据。如果 First Person 正在运行，导航会降级为 Free Flight，而不是直接退出。

## 不受离群点主导的相机构图

按照完整 AABB 执行传统 mesh-style fit 通常不适合捕获场景：少量远端 floater 就可能移动目标，或把相机推得很远，使真正有意义的内容变得很小。

Viewer 会推导更稳健、可复用的 frame：

- MGS 使用空间 Region 元数据与作者 splat 权重。
- Streamed SOG 使用 leaf 元数据和 finest-available splat count。
- 常驻资产对内容分布采样，而不是只信任最外层 bounds。

稳健 frame 会确定视觉目标、主体内容尺度、完整覆盖尺度、near/far plane 与 Orbit 范围。完整 bounds 仍用于安全覆盖，但不会自动支配首帧构图。如果无法推导有限的稳健 frame，Viewer 会报告原因并回退到 asset bounds；两者都失败时则保留当前相机。

**Camera framing** 面板提供三种策略：

| 模式 | 行为 |
| --- | --- |
| **Metric Hero** | 让相机与稳健目标保持明确的物理距离。默认是 55 米、每米一个 world unit；两项均可调整。 |
| **Fit Content** | 适配稳健主体内容尺度，适合紧凑的物体型捕获。 |
| **Authored** | 恢复 Package view 或 Viewer 捕获相机的精确位置、目标、投影与 FOV。 |

**Refit camera** 会在修改尺度或距离后重新应用当前模式。捕获当前相机后即可选择 **Authored**；如果已加载的 Package 带有 build provenance，还可以导出严格的 `.myth-gaussian-view.json` handoff。Viewer 不会编辑 Build Recipe；请使用 [Myth Gaussian Toolchain](https://panxinmiao.github.io/myth-gaussian-toolchain/zh/guide/publish-package)应用 handoff。

## Orbit 与 First Person 控制

Viewer 默认使用 Orbit，并将 First Person 作为具有两种约束的一种统一导航模式：

- **Collision** 使用 resident voxel companion 或 Package MCS source，并提供重力、跳跃与 Point-and-Go。
- **Free Flight** 不依赖碰撞资产，提供直接 no-clip 移动。

控制方式：

- `Tab` 从当前 Orbit 位置进入 First Person，或返回 Orbit。没有安全的 authenticated collision spawn 时使用 Free Flight。
- Collision 模式中，**Choose Walk spawn on surface** 可在 occupied surface 上选择安全 spawn。对于 MCS，rendered pick 只提供 candidate，必须由 authenticated collision 确认。左键或单指点击设置 Point-and-Go 目标；`WASD` 手动移动并取消目标；`Space` 跳跃。
- 按住鼠标右键进入 Direct look。Free Flight 中，Direct 状态下使用 `WASD` 移动，`Space`/`Q` 上升或下降。
- `N` 在 collision 与 No-clip 之间切换。只有角色 capsule 不与实体空间重叠时，才能恢复 collision。
- `R` 返回当前 First Person session 的 spawn 与保存的约束模式。
- `Escape` 是释放 Direct pointer capture 的安全兜底。

Point-and-Go 使用直线 steering。障碍阻止到达时会报告 `Blocked`，但不会进行 navmesh pathfinding。

当 Package 0.17 visual 带有 MCS companion 时，Viewer 会创建 Package-owned
`MythCollisionWalkSession`。进入 Collision 或选择目标会请求 current/swept capsule 的
完整 coverage；请求 pending 时相机与 controller 保持不变。terminal stream 或 coverage
contract failure 会降级到 Free Flight，而不会把未知空间当作 empty。移除 collision 或
替换 Package 会释放 active/pending coverage lease。

## 连接 resident voxel collision companion

`WalkControls`、`FirstPersonConstraint` 和 `CharacterCollisionQuery` 不依赖 Gaussian feature。`3dgs-voxel` 在此基础上增加 PlayCanvas/SplatTransform voxel 1.1 loader 与坐标 adapter。

Voxel companion 是独立碰撞资产，不会从 Gaussian 文件名隐式推断。将其连接到 Gaussian node 时必须应用 render-frame adapter：

```rust
let voxel_handle = engine
    .assets
    .load_voxel_collision_async("assets/3dgs/scene.voxel.json")
    .await?;
let voxel_asset = engine
    .assets
    .voxel_collisions
    .get(voxel_handle)
    .expect("voxel handle 已完成加载");

let voxel_to_world = gaussian_node_to_world
    * playcanvas_voxel_to_gaussian_render_local_transform();
let world_query = TransformedCollision::new(voxel_asset.as_ref(), voxel_to_world)?;

let eye = Vec3::new(0.0, 1.6, 0.0);
let mut walk = WalkControls::new(eye, eye + Vec3::NEG_Z);
walk.spawn_near_voxel(&world_query, eye, VoxelWalkSpawnPolicy::default())?;

// 仅在 backend 确认 pointer capture 后启用 look。
walk.update(camera_transform, &engine.input, &world_query, look_enabled, dt)?;
```

`TransformedCollision` 支持任意资源旋转，要求 uniform scale 且无 shear。world-vertical capsule 会逆变换成 source-local oriented capsule；重力和地面法线判定保持在世界坐标中。角色半径、eye height、step、skin 和移动速度属于应用策略，而不是 voxel 文件属性。

无需 collision query 即可创建 Free Flight：

```rust
let mut first_person = WalkControls::new_free_flight(eye, eye + Vec3::NEG_Z);
first_person.update_free_flight(camera_transform, &engine.input, look_enabled, dt)?;
```

## 查询 CPU 可读 mesh geometry

`Camera::screen_ray` 将 render-target 位置转换为跨平台 world ray。随后，`Scene::raycast` 可以对 CPU 可读的静态 triangle mesh 执行场景权威查询：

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

查询使用 Scene 缓存的 world transform；编辑 transform 后应调用 `scene.update_matrix_world()`。结果同时报告 `limitations`。Skinned、morphed、非 triangle 或 CPU 不可读的 geometry 不会被静默当作精确 miss；只有可以接受 bounds fallback 时才应显式启用 `allow_bounds`。

CPU `Scene::raycast` 不查询 Gaussian fragment。应使用 visual picking 查询实际渲染的 Gaussian 画面。

## 拾取已提交的 Gaussian 画面

启用 `3dgs` 后，应用可以针对后续提交的某个 view 排队非阻塞拾取。请求按 FIFO 处理，每个合格 view 最多推进一个请求：

```rust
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

坐标使用 render target 物理像素，原点位于左上角。Web UI 必须根据 canvas backing size 转换 CSS 坐标。

结果描述已提交画面中的可见位置，但不会使该位置自动变得可导航。Collision 与 Point-and-Go 仍使用 active resident 或 authenticated MCS authority；Gaussian hit 只提供显式 candidate。当前 coverage 包含 `VisualPickCoverage::GAUSSIAN`，不包含 opaque mesh。默认 alpha threshold 为 `0.3`，因此 `hit: None` 既不排除同像素上的 opaque mesh，也不排除阈值以下仍可见的 Gaussian。

每个请求都应轮询至完成，或在放弃时调用 `cancel_visual_pick`。

## 相关文档

- 资产加载、MGS LOD 与部署 → [加载与 Gaussian 流式传输](/zh/advanced/3dgs-streaming)
- Package view 与相机 handoff → [发布 Gaussian Package](https://panxinmiao.github.io/myth-gaussian-toolchain/zh/guide/publish-package)
