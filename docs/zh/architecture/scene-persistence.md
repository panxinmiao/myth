# 场景保存与加载

Myth 的 `myth_scene_io` 提供独立的场景文档层，供应用和未来的可视化编辑器共同使用。它只处理 CPU 侧数据，不需要窗口、渲染器或 GPU。总入口 crate 启用可选的 `scene-io` 后，通过 `myth::scene_io` 访问；现有的 `gltf`、`3dgs`、`http`、`debug_view` 会向该可选 crate 转发功能，但不会单独启用场景持久化。

## 编辑文档与运行时

`SceneDocument` 保存 `format: "myth-scene"`、`version: 2`、带类型的资源表、节点、有序根节点和子节点、活动相机 ID，以及场景设置、动画、行为和 world-marker。节点与资源使用文档范围内的字符串 ID；运行时句柄、组件 UUID 和派生渲染数据在加载时重新建立。`from_json` / `read_from_file` 将第一版文件升级到第二版，保留原有 ID 和作者参数；新保存的文件使用第二版。

```text
SceneDocument + 外部源资源
            │ 校验、解析资源
            ▼
     独立的 LoadedScene
     scene + assets + bindings
            │ 编辑后 snapshot
            ▼
      SceneDocument JSON
```

`instantiate(asset_base).await` 返回新的 `LoadedScene`，由调用方在成功后决定是否替换当前场景。应一起保留其场景、资源服务器和绑定信息：句柄属于对应的资源存储，绑定信息记录后续保存所需的资源来源。

`snapshot()` 捕获当前受支持的编辑结果，保留已有节点 ID，并为新建的普通节点分配 ID。文档与运行时不会持续自动同步，需要保存或检查编辑结果时再生成快照。

## 最小保存与重载示例

使用总入口 crate 时启用 `scene-io`，并添加启用 `macros`、`rt-multi-thread` 的 Tokio。原生外部资源加载需要 Tokio 运行时，仅使用通用异步执行器不足以驱动这些加载器。

```rust
use std::path::Path;
use myth::{math::Vec3, scene::{Camera, Light}, scene_io::*};

#[tokio::main]
async fn main() -> Result<()> {
    let mut document = SceneDocument::new();
    document.assets.insert("geometry".into(),
        AssetDocument::Geometry(GeometryDocument::Box { size: [1.0; 3] }));
    document.assets.insert("material".into(),
        AssetDocument::Material(MaterialDocument::physical(
            [0.3, 0.6, 0.9, 1.0], 0.4, 0.1)));

    let mut object = NodeDocument::new("box");
    object.mesh = Some(MeshDocument::new("geometry", "material"));
    let mut camera = NodeDocument::new("camera");
    camera.transform.translation = [0.0, 0.0, 5.0];
    camera.camera = Some(CameraDocument::from_runtime(
        &Camera::new_perspective(60.0, 16.0 / 9.0, 0.1))?);
    let mut sun = NodeDocument::new("sun");
    sun.light = Some(LightDocument::from_runtime(
        &Light::new_directional(Vec3::ONE, 3.0))?);
    document.nodes = vec![object, camera, sun];
    document.roots = vec!["box".into(), "camera".into(), "sun".into()];
    document.active_camera = Some("camera".into());

    let mut loaded = document.instantiate(Path::new(".")).await?;
    let object = loaded.node("box").unwrap();
    loaded.scene.edit_node(object).set_position(1.0, 0.0, 0.0);
    let expected = loaded.snapshot()?;
    loaded.save_to_file("scene.myth-scene.json")?;
    drop(loaded);
    let mut reopened = SceneDocument::load_from_file("scene.myth-scene.json").await?;
    assert_eq!(reopened.snapshot()?, expected);
    Ok(())
}
```

重载会建立全新的场景和资源存储。比较的是作者保存的内容，不依赖句柄分配顺序，也不涉及 GPU 渲染。

## 内容范围

| 内容 | 保存的数据 |
| --- | --- |
| 层级与 Mesh | 局部 TRS、名称、可见性、根节点和子节点顺序、共享几何/材质引用、渲染顺序和阴影标志 |
| 相机与灯光 | 投影、完整抗锯齿参数、可选调试视图；四种灯光及阴影设置 |
| 环境与效果 | IBL 来源及配置、纯色/渐变/纹理/程序化天空、色调映射和 LUT、Bloom、SSAO、SSGI、SSR 及 SSSS 开关 |
| 几何与材质 | Box/Sphere/Plane 生成参数、glTF 几何定位信息；Unlit/Phong/Physical 参数、纹理槽、UV 变换及导入材质覆盖 |
| 纹理 | 图片/HDR 来源、色彩空间与 mipmap 设置、棋盘纹理、glTF 纹理子资源 |
| Gaussian（`3dgs`） | PLY/MGS 来源、实例显现参数、裁剪范围、LOD 约束、原生表面/材质及投射阴影设置 |
| 动画与变形 | 原生动画曲线、稳定节点绑定、启动设置、默认姿态、有序骨骼、逆绑定矩阵、蒙皮模式和 Morph 默认权重 |
| 注册表与自定义材质 | 具有逻辑 ID 的 SSS profile、材质 SSS 引用和 SSR 标记；已注册自定义材质的版本、参数及着色器契约 |
| SceneLogic | 已注册行为的类型、版本、参数、可选状态及节点/资源引用，保留执行顺序 |
| World-marker | 有序批次与标记、图集引用、位置/尺寸/UV/颜色/优先级、遮挡策略、显隐及去重叠参数 |

旋转使用单位 XYZW 四元数，未特别注明的角度使用弧度。相机 `far: null` 表示透视相机的无限远平面；其他作者浮点数据要求为有限值。资源引用会检查目标是否存在且类型正确。

内置材质的参数修改可以直接捕获，包括关闭自动纹理同步时显式设置的 UV 矩阵覆盖。无法通过已登记来源重新生成的几何、图片或纹理修改，以及没有来源信息的资源句柄，会使捕获失败。需要自行构建绑定时，可通过 `resolve_assets` 获得包含资源来源和版本记录的 `ResolvedAssets`，再配合 `SceneBindings` 与 `capture_scene` 使用。

## 导入 glTF 与 Gaussian

启用 `gltf` 后，可以把模型放到指定的文档根节点下：

```rust
document.import_gltf("assets/model.glb", Path::new("."), "model").await?;
```

该接口导入 Myth Prefab 加载器所表达的层级、骨骼、蒙皮、Morph 和动画，保留几何/材质共享，并通过原始文件定位内嵌纹理。动画曲线转为原生文档数据，目标绑定到持久化节点 ID，重命名节点不会重新按名称猜测绑定。它不保证无损保存所有 glTF 扩展。几何和纹理的 `node_index` 仍与外部源文件及导入器相关；自动重新导入、源内容版本迁移及跨源文件修改的稳定子资源标识尚未实现。

启用 `3dgs` 后，在资源表登记 `GaussianSourceDocument::Ply { uri }` 或 `::Mgs { uri }`，并让节点的 `GaussianDocument` 引用对应的逻辑 ID。`GaussianDocument::from_runtime(&instance, asset_id)` 可以捕获已配置实例的作者参数，加载时再解析新的资源句柄。

MGS 加载会等待必要的常驻/启动内容就绪，其他页面仍按引擎流式机制加载。保存的是当前显现参数，不包含负责推进动画的时钟或回调，也不固定当时的页面驻留状态。

仓库示例支持可选的 glTF 和 PLY 输入：

```powershell
cargo run -p myth_scene_io --example scene_roundtrip --features gltf,3dgs -- <output-dir> [model.glb] [gaussian.ply]
```

## 文件保存与另存为

`from_json` / `to_json` 和原生 `read_from_file` 只处理文档解析与校验，不加载外部资源。原生异步 `load_from_file` 会进一步建立新的场景和资源服务器。

`SceneDocument::save_to_file` 按文档原样写入，资源相对路径以目标文件目录为基准。`LoadedScene::save_to_file` 会先捕获当前修改，再为另存为调整资源路径；也可以单独调用 `rebase_assets(old_base, new_base)`。

原生文件读写限制 JSON 大小为 64 MiB。保存先完成校验，再写入目标目录中的临时文件并替换目标，避免校验或写入失败时截断原文件。目标目录需要预先存在。另存为尽可能保留相对路径，跨磁盘使用绝对路径，HTTP URL 保持原样。

源资源仍然是外部文件：此阶段不复制、不打包资源，也不保证只移动 JSON 就能迁移整个场景。

## 明确的边界与验收

未知版本/字段、非法层级、丢失或类型错误的引用，以及不支持的内容都会报错。兼容入口支持第一版到第二版的升级，不承诺任意未来版本可读。

自定义材质和行为的代码由应用提供，文件保存可恢复的数据。未注册的 Rust 材质类型、任意闭包及未知编解码器版本会明确报错。渲染器设备配置、GUI 布局、选择状态和撤销历史不属于本格式。

GPU 分配、世界矩阵等派生数据、预处理环境贴图、脏标记和变更日志、时域历史、帧计数、流式驻留和编辑辅助图形批次属于临时状态，不写入文档。

验收链路为：构建/导入 → 实例化 → 编辑 → 保存 → 释放 → 使用全新存储重载 → 比较作者参数、层级、共享关系和恢复后的行为。CPU 测试验证持久化行为，不宣称验证了 GPU 图像等价性。运行时加载可参阅[资源管线](/zh/architecture/asset-pipeline)，流式资源归属可参阅[Gaussian 运行时](/zh/architecture/gaussian-runtime)。

## 动画编辑状态与播放状态

场景文件保存默认姿态、默认 Morph 权重、动画曲线和启动配置，不是任意一帧的完整运行时检查点。采样中的节点使用 rest pose 保存；播放时钟、已触发事件和上一帧渲染数据不写入普通场景。

`LoadedScene.bindings.animation` 保留明确的启动策略。需要修改下次加载时的启动时间、启用或暂停设置时，编辑该文档配置；运行时可编辑的速度、权重、循环模式由捕获流程读取。这样一次性动画播放结束导致的自动暂停不会改变下次打开场景的预期行为。

## 应用注册表

`SceneRegistries` 包含 `materials` 与 `behaviors` 两个注册表。应用注册自定义材质编解码器和行为编解码器后，使用：

```rust,ignore
let registries = SceneRegistries { materials, behaviors };
let mut loaded = document.instantiate_with_registries(".", &registries).await?;
loaded.save_to_file("scene.myth-scene.json")?;
let reopened = SceneDocument::load_from_file_with_registries(
    "scene.myth-scene.json", &registries,
).await?;
```

加载器保留注册表供后续 `snapshot()` 使用。行为编解码器从真实逻辑实例捕获参数和可选状态，通过上下文将句柄转为逻辑 ID；恢复时再解析新句柄。材质编解码器恢复后还会验证着色器源码/模板、defines、uniform 数据和纹理绑定契约，避免类型实现变化后静默加载成不同效果。

引擎内建的昼夜循环提供 `DayNightCycleCodec`：显式调用 `registries.behaviors.register("myth.day-night-cycle", 1, DayNightCycleCodec)?` 即可保存配置、时钟状态与太阳/月亮节点引用。加载不额外推进时钟；恢复后继续更新天空和方向光。默认注册表仍为空。

SSS profile 是资源表中的独立记录，可以被多个 Physical 材质共享。加载时分配新的注册表 ID，文档不会依赖进程内的 ID。SSR 的材质 ID 是标记值，按值保存。

材质编解码器可以通过 `validate_parameters` 在资源 I/O 前验证应用参数结构；默认实现不约束参数。严格的编解码器应使用拒绝未知字段的 DTO，并通过 `behavior_json_value` 等受检查的转换拒绝非有限浮点。类型、版本、着色器契约和资源引用的通用校验始终执行。

## 阶段与后续边界

| 阶段 | 成果 |
| --- | --- |
| M1 | 版本化静态场景、资源来源、稳定 ID、原子保存、另存为和 Gaussian |
| M2 | 动态 glTF、原生曲线、骨骼/蒙皮、Morph 与作者启动配置 |
| M3 | SSS/SSR 材质数据、自定义材质编解码器、行为编解码器和 world-marker |

这些阶段完成的是可编辑场景的持久化。外部源文件重新导入后的自动合并、任意原始几何/图片修改的资源导出、glTF/GLB 通用导出、项目资源打包和精确运行时检查点属于独立工作。多个动画播放器同时驱动同一节点属性需要明确执行顺序，当前文档会拒绝此类歧义。
